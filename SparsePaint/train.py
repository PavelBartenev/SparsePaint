# ---------------------------------------------------------------
# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for I2SB. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

from __future__ import absolute_import, division, print_function, unicode_literals

import os
import sys
import random
import argparse

import copy
from pathlib import Path
from datetime import datetime

import yaml
from configs.defaults import DEFAULT_ARGS

import numpy as np
import torch
from torch.multiprocessing import Process

from logger import Logger
from distributed_util import init_processes
from corruption import build_corruption
from dataset import imagenet
from dataset.mri_datasets import MSLesSegDataset, swap_and_crop
from i2sb import SparsePaintRunner, download_ckpt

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

    if opt.ckpt is not None:
        ckpt_file = RESULT_DIR / opt.ckpt / opt.ckpt_name
        assert ckpt_file.exists()
        opt.load = ckpt_file
    else:
        opt.load = None

    # ========= auto assert =========
    assert opt.batch_size % opt.microbatch == 0, (
        f"{opt.batch_size=} is not dividable by {opt.microbatch}!"
    )
    return opt


def main(opt):
    log = Logger(opt.global_rank, opt.log_dir)
    log.info("=======================================================")
    log.info("         Image-to-Image Schrodinger Bridge")
    log.info("=======================================================")
    log.info("Command used:\n{}".format(" ".join(sys.argv)))
    log.info(f"Experiment ID: {opt.name}")

    # set seed: make sure each gpu has differnet seed!
    if opt.seed is not None:
        set_seed(opt.seed + opt.global_rank)
    
    train_dataset = MSLesSegDataset(root_dir=opt.root_dir, transform=swap_and_crop, target_shape=opt.image_size)
    
    # note: images should be normalized to [-1,1] for corruption methods to work properly

    if opt.corrupt == "mixture":
        import corruption.mixture as mix
        train_dataset = mix.MixtureCorruptDatasetTrain(opt, train_dataset)
        val_dataset = mix.MixtureCorruptDatasetVal(opt, val_dataset)

    run = SparsePaintRunner(opt, log)
    run.train(opt, train_dataset)
    log.info("Finish!")

if __name__ == '__main__':
    opt = create_training_options()

    download_ckpt("data/")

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
            p = Process(target=init_processes, args=(global_rank, global_size, main, opt))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()
    else:
        torch.cuda.set_device(opt.gpu_id)
        opt.global_rank = 0
        opt.local_rank = 0
        opt.global_size = 1
        init_processes(0, opt.n_gpu_per_node, main, opt)
