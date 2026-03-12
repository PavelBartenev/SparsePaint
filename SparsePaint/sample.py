# ---------------------------------------------------------------
# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for I2SB. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

import os
import copy
import argparse
import random
from pathlib import Path
from easydict import EasyDict as edict
import psutil

import numpy as np
import yaml

from configs.defaults import DEFAULT_ARGS

import torch
import torch.distributed as dist
from torch.multiprocessing import Process
from torch.utils.data import DataLoader, Subset
from torch_ema import ExponentialMovingAverage
import torchvision.utils as tu

from logger import Logger
import distributed_util as dist_util
from i2sb import download_ckpt, SparsePaintRunner
from corruption import build_corruption
from dataset import imagenet
from i2sb import ckpt_util

from dataset.mri_datasets import MSLesSegHealthyDataset, swap_and_crop_healthy

import colored_traceback.always
from ipdb import set_trace as debug

RESULT_DIR = Path("results")

def set_seed(seed):
    # https://github.com/pytorch/pytorch/issues/7068
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.

def build_parser():
    parser = argparse.ArgumentParser()
    for spec in DEFAULT_ARGS:
        spec_local = spec.copy()
        flags = spec_local.pop("flags")
        parser.add_argument(*flags, **spec_local)
    return parser


def create_training_options():
    parser = build_parser()

    # ---------- PASS 1: read --config only ----------
    partial_opt, _ = parser.parse_known_args()
    if partial_opt.config is not None:
        with open(partial_opt.config, "r") as f:
            cfg = yaml.safe_load(f) or {}

        # normalize YAML keys to argparse dest names: my_key -> my_key, my-key -> my_key
        cli_dests = {a.dest for a in parser._actions}
        normalized_cfg = {}
        for k, v in cfg.items():
            k_norm = k.replace("-", "_")
            if k_norm in cli_dests:
                normalized_cfg[k_norm] = v

        # YAML overrides hardcoded defaults,
        # but will still be overridden by CLI in the second parse
        parser.set_defaults(**normalized_cfg)

    # ---------- PASS 2: full parse, with precedence ----------
    opt = parser.parse_args()
    # Now we have: CLI > YAML > hardcoded defaults

    # ========= auto setup =========
    opt.device = "cuda" if opt.gpu is None else f"cuda:{opt.gpu}"
    if opt.name is None:
        opt.name = opt.corrupt
    opt.distributed = opt.n_gpu_per_node > 1
    opt.use_fp16 = False  # disable fp16 for training

    # log ngc meta data
    if "NGC_JOB_ID" in os.environ:
        opt.ngc_job_id = os.environ["NGC_JOB_ID"]

    # ========= path handle =========
    if opt.dataset_dir is not None:
        opt.dataset_dir = Path(opt.dataset_dir)
    if opt.log_dir is not None:
        opt.log_dir = Path(opt.log_dir)
    if opt.root_dir is not None:
        opt.root_dir = Path(opt.root_dir)

    os.makedirs(opt.log_dir, exist_ok=True)
    opt.ckpt_path = RESULT_DIR / opt.name
    os.makedirs(opt.ckpt_path, exist_ok=True)

    if opt.ckpt_name is not None:
        ckpt_file = opt.ckpt_path / opt.ckpt_name
        assert ckpt_file.exists()
        opt.load = ckpt_file
    else:
        opt.load = None

    # ========= auto assert =========
    assert opt.batch_size % opt.microbatch == 0, (
        f"{opt.batch_size=} is not dividable by {opt.microbatch}!"
    )
    return opt

def build_subset_per_gpu(opt, dataset, log):
    n_data = len(dataset)
    n_gpu  = opt.global_size
    n_dump = (n_data % n_gpu > 0) * (n_gpu - n_data % n_gpu)

    # create index for each gpu
    total_idx = np.concatenate([np.arange(n_data), np.zeros(n_dump)]).astype(int)
    idx_per_gpu = total_idx.reshape(-1, n_gpu)[:, opt.global_rank]
    log.info(f"[Dataset] Add {n_dump} data to the end to be devided by {n_gpu=}. Total length={len(total_idx)}!")

    # build subset
    indices = idx_per_gpu.tolist()
    subset = Subset(dataset, indices)
    log.info(f"[Dataset] Built subset for gpu={opt.global_rank}! Now size={len(subset)}!")
    return subset

def collect_all_subset(sample, log):
    batch, *xdim = sample.shape
    gathered_samples = dist_util.all_gather(sample, log)
    gathered_samples = [sample.cpu() for sample in gathered_samples]
    # [batch, n_gpu, *xdim] --> [batch*n_gpu, *xdim]
    return torch.stack(gathered_samples, dim=1).reshape(-1, *xdim)

def build_partition(opt, full_dataset, log):
    n_samples = len(full_dataset)

    part_idx, n_part = [int(s) for s in opt.partition.split("_")]
    assert part_idx < n_part and part_idx >= 0
    assert n_samples % n_part == 0

    n_samples_per_part = n_samples // n_part
    start_idx = part_idx * n_samples_per_part
    end_idx = (part_idx+1) * n_samples_per_part

    indices = [i for i in range(start_idx, end_idx)]
    subset = Subset(full_dataset, indices)
    log.info(f"[Dataset] Built partition={opt.partition}, {start_idx=}, {end_idx=}! Now size={len(subset)}!")
    return subset

def build_val_dataset(opt, log, corrupt_type):
    if "sr4x" in corrupt_type:
        val_dataset = imagenet.build_lmdb_dataset(opt, log, train=False) # full 50k val
    elif "inpaint" in corrupt_type:
        mask = corrupt_type.split("-")[1]
        val_dataset = imagenet.InpaintingVal10kSubset(opt, log, mask) # subset 10k val + mask
    elif corrupt_type == "mixture":
        from corruption.mixture import MixtureCorruptDatasetVal
        val_dataset = imagenet.build_lmdb_dataset_val10k(opt, log)
        val_dataset = MixtureCorruptDatasetVal(opt, val_dataset) # subset 10k val + mixture
    else:
        val_dataset = imagenet.build_lmdb_dataset_val10k(opt, log) # subset 10k val

    # build partition
    if opt.partition is not None:
        val_dataset = build_partition(opt, val_dataset, log)
    return val_dataset

def get_recon_imgs_fn(opt, nfe):
    sample_dir = RESULT_DIR / opt.name / "samples_nfe{}{}".format(
        nfe, "_clip" if opt.clip_denoise else ""
    )
    os.makedirs(sample_dir, exist_ok=True)

    recon_imgs_fn = sample_dir / "recon{}.pt".format(
        "" if opt.partition is None else f"_{opt.partition}"
    )
    return recon_imgs_fn

def compute_batch(ckpt_opt, out):
    clean_img, mask, y = out
    corrupt_img = clean_img * (1. - mask) + mask
    x1          = clean_img * (1. - mask) + mask * torch.randn_like(clean_img)

    cond = clean_img.detach() if ckpt_opt.autoregression else None

    return corrupt_img, x1, mask, cond, y

@torch.no_grad()
def main(opt):
    log = Logger(opt.global_rank, ".log")

    #ckpt_opt = ckpt_util.build_ckpt_option(opt, log, RESULT_DIR / opt.ckpt)

    nfe = opt.nfe or opt.interval - 1

    val_dataset = MSLesSegHealthyDataset(mri_dir=opt.mri_dir, mask_dir=opt.mask_dir,
                                         filenames_file=opt.filenames_file, 
                                         mri_transform=swap_and_crop_healthy, 
                                         mask_transform=None, target_shape=opt.image_size,
                                         start=opt.start, end=opt.end)
        
    n_samples = len(val_dataset)

    # build dataset per gpu and loader
    subset_dataset = build_subset_per_gpu(opt, val_dataset, log)
    val_loader = DataLoader(subset_dataset,
        batch_size=opt.batch_size, shuffle=False, pin_memory=True, num_workers=1, drop_last=False,
    )

    # build runner
    runner = SparsePaintRunner(opt, log, save_opt=False)

    # handle use_fp16 for ema
    if opt.use_fp16:
        print('\n using fp16 \n')
        runner.ema.copy_to() # copy weight from ema to net
        runner.net.diffusion_model.convert_to_fp16()
        runner.ema = ExponentialMovingAverage(runner.net.parameters(), decay=0.99) # re-init ema with fp16 weight

    # create save folder
    recon_imgs_fn = get_recon_imgs_fn(opt, nfe)
    log.info(f"Recon images will be saved to {recon_imgs_fn}!")

    recon_imgs = []
    ys = []
    num = 0
    prev_slice = None

    if opt.autoregression:
        log.info("Sampling with autoregression")
        
    for loader_itr, out in enumerate(val_loader):
        corrupt_img, x1, mask, cond, y = compute_batch(opt, out)

        if opt.autoregression and loader_itr % 40 > 0:
            cond = prev_slice
            assert opt.batch_size == 1

        xs, _ = runner.ddpm_sampling(
            opt, x1, mask=mask, cond=cond, clip_denoise=opt.clip_denoise, nfe=nfe, verbose=opt.n_gpu_per_node==1
        )
        
        print(xs.shape, xs.dtype)
        recon_img = xs[:, 0, ...].to(opt.device)

        assert recon_img.shape == corrupt_img.shape

        # [-1,1]
        gathered_recon_img = collect_all_subset(recon_img, log)
        recon_imgs.append(gathered_recon_img)

        prev_slice = gathered_recon_img

        if opt.autoregression:
            assert prev_slice.shape == cond.shape

        y = y.to(opt.device)
        gathered_y = collect_all_subset(y, log)
        ys.append(gathered_y)

        num += len(gathered_recon_img)
        log.info(f"Collected {num} recon images!")
        dist.barrier()

    del runner

    arr = torch.cat(recon_imgs, axis=0)[:n_samples]
    label_arr = torch.cat(ys, axis=0)[:n_samples]

    if opt.global_rank == 0:
        torch.save({"arr": arr, "label_arr": label_arr}, recon_imgs_fn)
        log.info(f"Save at {recon_imgs_fn}")
    dist.barrier()

    log.info(f"Sampling complete! Collect recon_imgs={arr.shape}, ys={label_arr.shape}")


if __name__ == '__main__':
    opt = create_training_options()

    # one-time download: ADM checkpoint
    download_ckpt("data/")

    set_seed(opt.seed)

    if opt.distributed:
        size = opt.n_gpu_per_node

        processes = []
        for rank in range(size):
            opt = copy.deepcopy(opt)
            opt.local_rank = rank
            global_rank = rank + opt.node_rank * opt.n_gpu_per_node
            global_size = opt.num_proc_node * opt.n_gpu_per_node
            opt.global_rank = global_rank
            opt.global_size = global_size
            print('Node rank %d, local proc %d, global proc %d, global_size %d' % (opt.node_rank, rank, global_rank, global_size))
            p = Process(target=dist_util.init_processes, args=(global_rank, global_size, main, opt))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()
    else:
        torch.cuda.set_device(opt.gpu_id)
        opt.global_rank = 0
        opt.local_rank = opt.gpu_id
        opt.global_size = 1
        dist_util.init_processes(0, opt.n_gpu_per_node, main, opt)
