from PIL import Image
#import blobfile as bf
#from mpi4py import MPI
import numpy as np
import scipy
import os
import nibabel as nib
import torch
from torch.utils.data import DataLoader, Dataset

from scipy.ndimage import distance_transform_edt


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


def get_xyz_map(target_shape: tuple) -> np.ndarray:
    assert len(target_shape) == 3 

    x_map, y_map, z_map = np.zeros(target_shape), np.zeros(target_shape), np.zeros(target_shape)

    x_map += np.expand_dims(np.arange(0, target_shape[0]), axis=(1, 2))
    y_map += np.expand_dims(np.arange(0, target_shape[1]), axis=(0, 2))
    z_map += np.expand_dims(np.arange(0, target_shape[2]), axis=(0, 1))

    return np.stack((x_map, y_map, z_map), axis=0)


def get_normalized_xyz_map(shape):
    assert len(shape) == 3
    D, H, W = shape

    x = np.linspace(-1, 1, D, dtype=np.float32)[:, None, None]
    y = np.linspace(-1, 1, H, dtype=np.float32)[None, :, None]
    z = np.linspace(-1, 1, W, dtype=np.float32)[None, None, :]

    x_map = np.broadcast_to(x, (D, H, W))
    y_map = np.broadcast_to(y, (D, H, W))
    z_map = np.broadcast_to(z, (D, H, W))

    return np.stack((x_map, y_map, z_map), axis=0)


def signed_distance_field(
    mask: np.ndarray,
    spacing=None,
    max_dist=None,
    normalize: bool = False,
) -> np.ndarray:
    """
    Compute signed distance field (SDF) from a binary mask.

    Parameters
    ----------
    mask : np.ndarray
        nD binary array. Non-zero / True = inside object (lesion), 0 / False = background.
    spacing : sequence of floats, optional
        Voxel spacing for each axis (e.g. (sx, sy, sz)). If None, spacing = 1 for all dims.
    max_dist : float, optional
        If given, distances are clipped to [-max_dist, max_dist].
    normalize : bool, optional
        If True, normalize SDF to [-1, 1] after clipping (if max_dist provided),
        or by the max absolute distance if max_dist is None.

    Returns
    -------
    sdf : np.ndarray
        Signed distance map with same shape as mask.
        Negative inside mask, positive outside, ~0 at boundary.
    """
    mask = mask.astype(bool)

    if spacing is None:
        spacing = [1.0] * mask.ndim

    # Distance to background (for inside points)
    inside_dist = distance_transform_edt(mask, sampling=spacing)
    # Distance to foreground (for outside points)
    outside_dist = distance_transform_edt(~mask, sampling=spacing)

    # Negative outside, positive inside
    sdf = inside_dist
    sdf[~mask] = -outside_dist[~mask]

    # Optional clipping
    if max_dist is not None:
        sdf = np.clip(sdf, -max_dist, max_dist)

    if normalize:
        max_abs = np.max(np.abs(sdf))
        if max_abs > 0:
            sdf = sdf / max_abs

    return sdf


def load_data(
    *, data_dir, batch_size, image_size, class_cond=False, deterministic=False, use_sdf=False,
    use_coord_grid=False):

    dataset = MSLesSegDataset(root_dir=data_dir, transform=swap_and_crop, target_shape=image_size,
                              use_sdf=use_sdf, use_coord_grid=use_coord_grid)

    if deterministic:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=1, drop_last=True
        )
    else:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, num_workers=1, drop_last=True
        )
    while True:
        yield from loader


def _list_image_files_recursively(data_dir):
    results = []
    for entry in sorted(bf.listdir(data_dir)):
        full_path = bf.join(data_dir, entry)
        ext = entry.split(".")[-1]
        if "." in entry and ext.lower() in ["jpg", "jpeg", "png", "gif"]:
            results.append(full_path)
        elif bf.isdir(full_path):
            results.extend(_list_image_files_recursively(full_path))
    return results


class ImageDataset(Dataset):
    def __init__(self, resolution, image_paths, classes=None, shard=0, num_shards=1):
        super().__init__()
        self.resolution = resolution
        self.local_images = image_paths[shard:][::num_shards]
        self.local_classes = None if classes is None else classes[shard:][::num_shards]

    def __len__(self):
        return len(self.local_images)

    def __getitem__(self, idx):
        path = self.local_images[idx]
        with bf.BlobFile(path, "rb") as f:
            pil_image = Image.open(f)
            pil_image.load()

        # We are not on a new enough PIL to support the `reducing_gap`
        # argument, which uses BOX downsampling at powers of two first.
        # Thus, we do it by hand to improve downsample quality.
        while min(*pil_image.size) >= 2 * self.resolution:
            pil_image = pil_image.resize(
                tuple(x // 2 for x in pil_image.size), resample=Image.BOX
            )

        scale = self.resolution / min(*pil_image.size)
        pil_image = pil_image.resize(
            tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
        )

        arr = np.array(pil_image.convert("RGB"))
        crop_y = (arr.shape[0] - self.resolution) // 2
        crop_x = (arr.shape[1] - self.resolution) // 2
        arr = arr[crop_y : crop_y + self.resolution, crop_x : crop_x + self.resolution]
        arr = arr.astype(np.float32) / 127.5 - 1

        out_dict = {}
        if self.local_classes is not None:
            out_dict["y"] = np.array(self.local_classes[idx], dtype=np.int64)
        return np.transpose(arr, [2, 0, 1]), out_dict
    

class MSLesSegDataset(Dataset):
    def __init__(self, root_dir="/workspace/MSLesSeg_data/MSLesSeg_Dataset/train", 
                 start=1, end=53, target_shape=None, transform=None, healthy=False,
                 use_sdf=False, use_coord_grid=False):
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
        self.ms_prone_zone_files = []
        self.healthy = healthy
        self.use_sdf = use_sdf
        self.use_coord_grid = use_coord_grid

        if not healthy:
            for i in range(start, end + 1):
                pid = f"P{i}"
                mask_path = os.path.join(
                    root_dir, pid, "T1", f"{pid}_T1_MASK.nii.gz"
                )
                ms_prone_zone_path = os.path.join(
                    root_dir, pid, "T1", f"{pid}_T1_MS_PRONE_ZONE.nii.gz"
                )
                fixed_mask_path = os.path.join(
                    root_dir, pid, "T1", f"{pid}_T1_MASK_fixed.nii.gz"
                )

                if os.path.exists(fixed_mask_path):
                    self.data_files.append(fixed_mask_path)
                elif os.path.exists(mask_path):
                    self.data_files.append(mask_path)
                else:
                    print(f"[WARN] Missing file: {mask_path}")

                if os.path.exists(ms_prone_zone_path):
                    self.ms_prone_zone_files.append(ms_prone_zone_path)
                else:
                    print(f"[WARN] Missing file: {ms_prone_zone_path}")
        else:
            ms_prone_zone_path = os.path.join(root_dir, 'ms_prone_zone')

            for filename in sorted(os.listdir(ms_prone_zone_path)):
                self.data_files.append(os.path.join(ms_prone_zone_path, filename))
                self.ms_prone_zone_files.append(os.path.join(ms_prone_zone_path, filename))

    def __len__(self):
        return len(self.data_files)

    def _resize(self, volume, target_shape):
        """Resize 3D volume to target_shape using trilinear interpolation."""
        factors = [t / s for t, s in zip(target_shape, volume.shape)]
        return scipy.ndimage.zoom(volume, zoom=factors, order=3)  # order=1 = linear
    
    def _resize_mri_pytorch(self, vol_np: np.ndarray, new_shape=(182, 218, 182)) -> np.ndarray:
        # vol_np: (Z, Y, X), any dtype; background=0
        v = torch.from_numpy(vol_np).float().unsqueeze(0).unsqueeze(0)  # [1,1,Z,Y,X]
        with torch.no_grad():
            out = torch.nn.functional.interpolate(
                v, size=new_shape, mode="nearest-exact")
        out = out.squeeze(0).squeeze(0).cpu().numpy()
        # cast back if you need original dtype
        if np.issubdtype(vol_np.dtype, np.integer):
            out = np.rint(out).astype(vol_np.dtype)
        else:
            out = out.astype(vol_np.dtype)
        return out

    def __getitem__(self, idx):
        mask = nib.load(self.data_files[idx]).get_fdata().astype("float32")
        ms_prone_zone = nib.load(self.ms_prone_zone_files[idx]).get_fdata().astype("float32")
            
        #swap and crop to (218, 160, 160)
        if self.transform is not None:
            mask = self.transform(mask)
            ms_prone_zone = self.transform(ms_prone_zone)

        assert len(mask.shape) == 3
        assert np.all(mask.shape == ms_prone_zone.shape)
        assert mask.shape[1] == mask.shape[2]

        #resize for smaller gpu
        if self.target_shape is not None and not np.all(self.target_shape == mask.shape):
            mask = self._resize_mri_pytorch(mask, self.target_shape)
            ms_prone_zone = self._resize_mri_pytorch(ms_prone_zone, self.target_shape)

        # Convert to tensor (C, D, H, W)
        mask = (np.expand_dims(mask, axis=0)).astype("float32")
        ms_prone_zone = (np.expand_dims(ms_prone_zone, axis=0)).astype("float32")

        if self.use_sdf:
            sdf = signed_distance_field(mask[0], max_dist=10, normalize=True).astype("float32")
            sdf = (np.expand_dims(sdf, axis=0)).astype("float32")
            data = sdf
        else:
            data = mask

        if self.use_coord_grid:
            xyz_map = get_normalized_xyz_map(mask[0].shape).astype("float32")
            cond = np.concatenate((ms_prone_zone, xyz_map), axis=0)
        else:
            cond = ms_prone_zone

        cond_dict = {'y' : cond}

        return data, cond_dict
    

class MSLesSegHealthyDataset(Dataset):
    def __init__(self, root_dir="/workspace/MSLesSeg_data/healthy_mri_flair", 
                 start=1, end=53, target_shape=None, transform=None,
                 use_coord_grid=False):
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
        self.ms_prone_zone_files = []
        self.use_coord_grid = use_coord_grid

        ms_prone_zone_path = os.path.join(root_dir, 'ms_prone_zone')

        for filename in sorted(os.listdir(ms_prone_zone_path)):
            self.ms_prone_zone_files.append(os.path.join(ms_prone_zone_path, filename))

    def __len__(self):
        return len(self.ms_prone_zone_files)

    def _resize(self, volume, target_shape):
        """Resize 3D volume to target_shape using trilinear interpolation."""
        factors = [t / s for t, s in zip(target_shape, volume.shape)]
        return scipy.ndimage.zoom(volume, zoom=factors, order=3)  # order=1 = linear
    
    def _resize_mri_pytorch(self, vol_np: np.ndarray, new_shape=(182, 218, 182)) -> np.ndarray:
        # vol_np: (Z, Y, X), any dtype; background=0
        v = torch.from_numpy(vol_np).float().unsqueeze(0).unsqueeze(0)  # [1,1,Z,Y,X]
        with torch.no_grad():
            out = torch.nn.functional.interpolate(
                v, size=new_shape, mode="nearest-exact")
        out = out.squeeze(0).squeeze(0).cpu().numpy()
        # cast back if you need original dtype
        if np.issubdtype(vol_np.dtype, np.integer):
            out = np.rint(out).astype(vol_np.dtype)
        else:
            out = out.astype(vol_np.dtype)
        return out

    def __getitem__(self, idx):
        ms_prone_zone = nib.load(self.ms_prone_zone_files[idx]).get_fdata().astype("float32")
            
        #swap and crop to (218, 160, 160)
        if self.transform is not None:
            ms_prone_zone = self.transform(ms_prone_zone)

        assert len(ms_prone_zone.shape) == 3
        assert ms_prone_zone.shape[1] == ms_prone_zone.shape[2]

        #resize for smaller gpu
        if self.target_shape is not None and not np.all(self.target_shape == ms_prone_zone.shape):
            ms_prone_zone = self._resize_mri_pytorch(ms_prone_zone, self.target_shape)

        # Convert to tensor (C, D, H, W)
        ms_prone_zone = (np.expand_dims(ms_prone_zone, axis=0)).astype("float32")

        if self.use_coord_grid:
            xyz_map = get_normalized_xyz_map(ms_prone_zone[0].shape).astype("float32")
            cond = np.concatenate((ms_prone_zone, xyz_map), axis=0)
        else:
            cond = ms_prone_zone

        cond_dict = {'y' : cond}

        return cond, cond_dict
