from torch.utils.data import Dataset
import os
import sys
import nibabel as nib
import torch
import numpy as np
import torch.utils.data as data
import nrrd
import scipy 

def slices_num_in_mask(mask, dim=2):
    left, right = np.where(mask > 0)[dim].min(), np.where(mask > 0)[dim].max()
    return right - left + 1


def swap_and_crop(arr: np.ndarray) -> np.ndarray:
    """
    Swap the first two dimensions of a 3D array of shape (182, 218, 182),
    then crop the last two dimensions symmetrically to obtain shape (218, 160, 160).

    :param arr: np.ndarray of shape (182, 218, 182)
    :return: np.ndarray of shape (218, 160, 160)
    """
    assert arr.shape == (182, 218, 182), f"Expected shape (182, 218, 182), got {arr.shape}"

    arr = np.swapaxes(arr, 0, 1)

    crop_h = (arr.shape[1] - 160) // 2
    crop_w = (arr.shape[2] - 160) // 2

    arr = arr[:, crop_h:crop_h + 160, :-crop_w * 2]

    return arr


def swap_and_crop_healthy(arr: np.ndarray) -> np.ndarray:
    """
    Swap the first two dimensions of a 3D array of shape (197, 233, 189),
    then crop in the same asymmetric style to obtain shape (218, 160, 160).

    :param arr: np.ndarray of shape (197, 233, 189)
    :return: np.ndarray of shape (218, 160, 160)
    """
    assert arr.shape == (197, 233, 189), f"Expected shape (197, 233, 189), got {arr.shape}"

    # Swap first two dimensions → (233, 197, 189)
    arr = np.swapaxes(arr, 0, 1)

    # Compute crop margins
    crop_d = (arr.shape[0] - 218) // 2  # for first dimension
    crop_h = (arr.shape[1] - 160) // 2  # symmetric crop for second dimension
    crop_w = (arr.shape[2] - 160) // 2  # asymmetric crop for third dimension (remove from end)

    # Apply the same asymmetric pattern as before
    arr = arr[
        crop_d:crop_d + 218,          # centered crop
        crop_h:crop_h + 160,          # centered crop
        :-crop_w * 2 - 1              # crop only from the end
    ]

    return arr


def resize_mri_pytorch(vol_np: np.ndarray, new_shape=(182, 218, 182), 
                       mode='trilinear', align_corners=None) -> np.ndarray:
    # vol_np: (Z, Y, X), any dtype; background=0
    v = torch.from_numpy(vol_np).float().unsqueeze(0).unsqueeze(0)  # [1,1,Z,Y,X]
    with torch.no_grad():
        out = torch.nn.functional.interpolate(
                v, size=new_shape, mode=mode, align_corners=align_corners)
    out = out.squeeze(0).squeeze(0).cpu().numpy()
    # cast back if you need original dtype
    if np.issubdtype(vol_np.dtype, np.integer):
        out = np.rint(out).astype(vol_np.dtype)
    else:
        out = out.astype(vol_np.dtype)
    return out


def norm_minus1_1(vol, mask=None, plow=0.5, phigh=99.5, eps=1e-8):
    vol = vol.astype(np.float32)

    # mask: ideally a brain mask; fallback to nonzero foreground
    if mask is None:
        mask = vol != 0

    vals = vol[mask]
    lo, hi = np.percentile(vals, [plow, phigh])

    vol = np.clip(vol, lo, hi)
    vol = (vol - lo) / (hi - lo + eps)   # -> [0, 1]
    vol = vol * 2 - 1                    # -> [-1, 1]
    return vol


class MyMSDataset(data.Dataset):
    def __init__(self, mris_path, masks_path, features_path=None, transform=None, 
                 target_transform=None, joint_transform=None, return_numpy=True, train=True, split_id=0, 
                 patients_count=-1):
        self.mris_path = mris_path
        self.masks_path = masks_path
        self.features_path = features_path
        self.return_numpy = return_numpy
        self.joint_transform = joint_transform
        self.transform = transform
        self.target_transform = target_transform

        self.max_pixel_val = 2905.0
        self.out_image_size = (256, 256)
        self.mask_threshold = 0.5

        self.train = train
        splits_path = '/workspace/MS-project/attention-cnn-MS-segmentation/datasets/6_splits.npy'
        splits = np.load(splits_path, allow_pickle=True)
        self.train_patients_id = splits[split_id]['train']
        self.val_patients_id = splits[split_id]['val']

        self.patients = sorted(os.listdir(self.mris_path), 
                               key=lambda dirname: int(dirname.split('-')[-1].split(' ')[0]))
        self.patients = [patient for patient in self.patients if 'do not use' not in patient and '59' not in patient] 

        assert len(self.patients) == len(os.listdir(self.masks_path))

        patients_id = self.train_patients_id if self.train else self.val_patients_id

        if patients_count > 0:
            patients_id = patients_id[1:patients_count] 

        mri_flair_slices, mask_slices, cr_flair_slices, entropy_slices, percentile_90_intensity = [], [], [], [], []
        for id in patients_id:
            sample = self.get_data(patient_id=id)
            mri_flair_slices += [slice for slice in list(sample['mri_flair'].transpose(2, 0, 1))]
            mask_slices += [slice for slice in list(sample['mask'].transpose(2, 0, 1))]
        
        ms_mask_present = np.array([int(mask_slice.sum() > 0) for mask_slice in mask_slices])

        self.mri_flair_slices = [mri_flair_slices[i] for i in range(len(mri_flair_slices)) if ms_mask_present[i] > 0]
        self.mask_slices = [mask_slices[i] for i in range(len(mask_slices)) if ms_mask_present[i] > 0]

    def __len__(self):
        return len(self.mri_flair_slices)

    def get_data(self, patient_idx=None, patient_id=None):
        if patient_id == None: # смотрим по порядковому номеру
            patient_name = self.patients[patient_idx]
            patient_id = patient_name.split('-')[1]
        else: # смотрим по его id
            patient_name = f'Patient-{patient_id}'

        patient_path = self.mris_path + '/' + patient_name
        
        mri = {'mri_t1':    nib.load(patient_path + f'/{patient_id}-T1.nii', mmap=False),
               'mri_flair': nib.load(patient_path + f'/{patient_id}-Flair.nii', mmap=False),
               'mri_t2':    nib.load(patient_path + f'/{patient_id}-T2.nii', mmap=False)}
        
        if self.return_numpy:
            mri = {'mri_t1':    mri['mri_t1'].get_fdata(),
                   'mri_flair': mri['mri_flair'].get_fdata(),
                   'mri_t2':    mri['mri_t2'].get_fdata()}

        mask_path = self.masks_path + f'/{patient_id}-LesionSeg-Flair_mc.seg.nrrd'
        mask, _ = nrrd.read(mask_path)

        if self.features_path is not None:
            features = {'CR_Flair': nib.load(f'{self.features_path}/{patient_name}/CR_Flair.nii.gz').get_fdata(),
                        'Entropy': nib.load(f'{self.features_path}/{patient_name}/Entropy.nii.gz').get_fdata(),
                        'Percentile_90_Intensity': nib.load(f'{self.features_path}/{patient_name}/Percentile_90_Intensity.nii.gz').get_fdata()}
            
            return {**mri, **features, 'mask': mask, 'patient_path': patient_path}
        else:
            return {**mri, 'mask': mask, 'patient_path': patient_path}
    
    def __getitem__(self, idx):
        mri_flair_slice = torch.Tensor(self.mri_flair_slices[idx])
        mask = torch.Tensor(self.mask_slices[idx])

        if self.joint_transform is not None:
            mri_flair_slice, cr_flair_slice, entropy_slice, percentile_90_intensity, mask = self.joint_transform([mri_flair_slice, cr_flair_slice, entropy_slice, percentile_90_intensity, mask])

        if self.transform is not None:
            mri_flair_slice = self.transform(mri_flair_slice)

        if self.target_transform is not None:
            mask = self.target_transform(mask)

        mri = mri_flair_slice.squeeze(0)
        y = torch.tensor([0])

        mri = ((mri / self.max_pixel_val) - 0.5) * 2 # [-1, 1]
        mri = mri.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
        mri = torch.nn.functional.interpolate(mri, size=self.out_image_size, mode='bilinear', align_corners=False)
        mri = mri.flatten(start_dim=0, end_dim=1)
        mri = mri.float()
        
        mask = mask.unsqueeze(0).unsqueeze(0)
        mask = torch.nn.functional.interpolate(mask, size=self.out_image_size, mode='bilinear', align_corners=False)
        mask = (mask > self.mask_threshold).to(torch.uint8)
        mask = mask.flatten(start_dim=0, end_dim=1)

        if self.train:
            return mri, mask, y, 0
        else:
            return mri, mask, y
        

class MSLesSegDataset(Dataset):
    def __init__(self, root_dir="/workspace/MSLesSeg_data/MSLesSeg_Dataset/train",
                 start=1, end=53, target_shape=None, transform=None):
        """
        Args:
            root_dir (str): Root directory of the dataset.
            start, end (int): Patient range.
            target_shape (tuple): Desired output shape (D, H, W).
            transform (callable, optional): Extra transform on tensor.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.target_shape = target_shape
        self.data_files = []
        self.mask_files = []

        self.min, self.max = -564.55475, 2495.587   # seems to be wrong

        for idx in range(start, end + 1):
            pid = f"P{idx}"
            mri_path = os.path.join(
                root_dir, pid, "T1", f"{pid}_T1_FLAIR.nii.gz"
            )
            mask_path = os.path.join(
                root_dir, pid, "T1", f"{pid}_T1_MASK.nii.gz"
            )

            fixed_mri_path = os.path.join(
                root_dir, pid, "T1", f"{pid}_T1_FLAIR_fixed.nii.gz"
            )
            fixed_mask_path = os.path.join(
                root_dir, pid, "T1", f"{pid}_T1_MASK_fixed.nii.gz"
            )

            if os.path.exists(fixed_mri_path):
                self.data_files.append(fixed_mri_path)
            elif os.path.exists(mri_path):
                self.data_files.append(mri_path)
            else:
                print(f"[WARN] Missing file: {mri_path}")

            if os.path.exists(fixed_mask_path):
                self.mask_files.append(fixed_mask_path)
            elif os.path.exists(mask_path):
                self.mask_files.append(mask_path)
            else:
                print(f"[WARN] Missing file: {mask_path}")

    def __len__(self):
        return len(self.data_files)
    

    def __getitem__(self, idx):
        mri = nib.load(self.data_files[idx]).get_fdata().astype("float32")
        mask = nib.load(self.mask_files[idx]).get_fdata().astype("float32")

        if self.transform is not None:
            mri = self.transform(mri) 
            mask = self.transform(mask)
        
        if self.target_shape is not None and not np.all(self.target_shape == mri.shape):
            mri = resize_mri_pytorch(mri, self.target_shape, mode='trilinear', align_corners=False)
            mask = resize_mri_pytorch(mask, self.target_shape, mode='nearest-exact')

        # Convert to tensor (C, D, H, W)
        mri = np.expand_dims(mri, axis=0).astype("float32")
        mask = np.expand_dims(mask, axis=0).astype("float32")

        #mri = 2 * (mri - self.min) / (self.max - self.min) - 1
        mri = norm_minus1_1(mri)

        y = torch.tensor([0])
        cond = torch.tensor([0])
    
        return torch.from_numpy(mri).float(), torch.from_numpy(mask).to(torch.uint8), y, cond
    

class MSLesSegHealthyDataset(Dataset):
    def __init__(self, mri_dir="/workspace/MSLesSeg_data/healthy_mri_flair/mri", 
                mask_dir="/workspace/MSLesSeg_data/healthy_mri_flair/gen_ms_masks",
                filenames_file="/workspace/MSLesSeg_data/healthy_mri_flair/mri_good_filenames.txt", 
                start=1, end=77, target_shape=None, mri_transform=None, mask_transform=None):
        """
        Args:
            root_dir (str): Root directory of the dataset.
            start, end (int): Patient range.
            target_shape (tuple): Desired output shape (D, H, W).
            transform (callable, optional): Extra transform on tensor.
        """
        self.mri_dir = mri_dir
        self.mask_dir = mask_dir
        self.filenames_file = filenames_file
        self.mri_transform = mri_transform
        self.mask_transform = mask_transform
        self.target_shape = target_shape
        self.data_files = []
        self.mask_files = []

        self.min, self.max = 0.0, 398.22265625

        desired_filenames = []
        if filenames_file is not None:
            with open(filenames_file, 'r') as file:
                for line in file:
                    desired_filenames.append(line.strip())

        for filename in sorted(os.listdir(mri_dir)):
            if filenames_file is None or filename in desired_filenames:
                self.data_files.append(os.path.join(mri_dir, filename))
            
        for filename in sorted(os.listdir(mask_dir)):
            if filenames_file is None or filename in desired_filenames:
                self.mask_files.append(os.path.join(mask_dir, filename))

        self.data_files = self.data_files[start - 1: end]
        self.mask_files = self.mask_files[start - 1: end]

        self.desired_filenames = desired_filenames

    def __len__(self):
        return len(self.data_files)

    def __getitem__(self, idx):
        mri = nib.load(self.data_files[idx]).get_fdata().astype("float32")
        mask = nib.load(self.mask_files[idx]).get_fdata().astype("float32")

        if self.mri_transform is not None:
            mri = self.mri_transform(mri)
        if self.mask_transform is not None:
            mask = self.mask_transform(mask)
        
        if self.target_shape is not None and not self.target_shape == mri.shape:
            mri = resize_mri_pytorch(mri, self.target_shape, mode='trilinear', align_corners=False)
        if self.target_shape is not None and not self.target_shape == mask.shape:
            mask = resize_mri_pytorch(mask, self.target_shape, mode='nearest-exact')

        # Convert to tensor (C, D, H, W)
        mri = np.expand_dims(mri, axis=0).astype("float32")
        mask = np.expand_dims(mask, axis=0).astype("float32")

        #mri = 2 * (mri - self.min) / (self.max - self.min) - 1
        mri = norm_minus1_1(mri)

        y = torch.tensor([0])

        return torch.from_numpy(mri).float(), torch.from_numpy(mask).to(torch.uint8), y

