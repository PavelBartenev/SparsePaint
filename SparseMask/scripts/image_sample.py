"""
Generate a large batch of image samples from a model and save them as a large
numpy array. This can be used to produce samples for FID evaluation.
"""

import argparse
import yaml
import os
import sys

import numpy as np
import torch as th
import torch.distributed as dist

sys.path.append("..")
from improved_diffusion.image_datasets import MSLesSegHealthyDataset

from improved_diffusion import dist_util, logger
from improved_diffusion.script_util import (
    NUM_CLASSES,
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    add_dict_to_argparser,
    args_to_dict,
)

from improved_diffusion.image_datasets import swap_and_crop_healthy


def create_argparser():
    defaults = dict(
        config=None,
        data_dir="",
        log_dir="",
        clip_denoised=True,
        num_samples=10000,
        batch_size=16,
        use_ddim=False,
        model_path="",
        device=None
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


def parse_args_with_yaml():
    parser = create_argparser()

    # pass 1: only to get --config (don’t fail on other args yet)
    args_partial, _ = parser.parse_known_args()
    if args_partial.config:
        with open(args_partial.config, "r") as f:
            cfg = yaml.safe_load(f) or {}
        # inject YAML as defaults -> lower priority than CLI, higher than code defaults
        parser.set_defaults(**cfg)

    # pass 2: full parse with proper precedence
    return parser.parse_args()


def main():
    args = parse_args_with_yaml()

    if args.device:
        os.environ["DEVICE"] = args.device

    dist_util.setup_dist()
    logger.configure(dir=args.log_dir)

    logger.log("creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    model.load_state_dict(
        dist_util.load_state_dict(args.model_path, map_location="cpu")
    )
    model.to(dist_util.dev(device=args.device))
    model.eval()

    logger.log("sampling...")
    all_images = []
    all_labels = []

    if args.image_cond:
        dataset = MSLesSegHealthyDataset(root_dir=args.data_dir,
                                         target_shape=args.image_size,
                                         transform=swap_and_crop_healthy,
                                         use_coord_grid=True)

    while len(all_images) * args.batch_size < args.num_samples:
        model_kwargs = {}
        if args.class_cond:
            classes = th.randint(
                low=0, high=NUM_CLASSES, size=(args.batch_size,), device=dist_util.dev(device=args.device)
            )
            model_kwargs["y"] = classes
        elif args.image_cond:
            cond = [th.from_numpy(dataset[idx][1]["y"]) for idx in range(len(all_images), len(all_images) + args.batch_size)]
            model_kwargs = {"y" : th.stack(cond).to(dist_util.dev(device=args.device))}

        sample_fn = (
            diffusion.p_sample_loop if not args.use_ddim else diffusion.ddim_sample_loop
        )    
    
        sample = sample_fn(
            model,
            (args.batch_size, 1) + tuple(args.image_size),
            clip_denoised=args.clip_denoised,
            model_kwargs=model_kwargs,
        )
        #sample = ((sample + 1) * 127.5).clamp(0, 255).to(th.uint8)
        #sample = sample.permute(0, 2, 3, 1)
        sample = sample.contiguous()

        gathered_samples = [th.zeros_like(sample) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered_samples, sample)  # gather not supported with NCCL
        all_images.extend([sample.cpu().numpy() for sample in gathered_samples])
        if args.class_cond:
            gathered_labels = [
                th.zeros_like(classes) for _ in range(dist.get_world_size())
            ]
            dist.all_gather(gathered_labels, classes)
            all_labels.extend([labels.cpu().numpy() for labels in gathered_labels])
        logger.log(f"created {len(all_images) * args.batch_size} samples")

    arr = np.concatenate(all_images, axis=0)
    arr = arr[: args.num_samples]
    if args.class_cond:
        label_arr = np.concatenate(all_labels, axis=0)
        label_arr = label_arr[: args.num_samples]
    if dist.get_rank() == 0:
        shape_str = "x".join([str(x) for x in arr.shape])
        out_path = os.path.join(logger.get_dir(), f"samples_{shape_str}.npz")
        logger.log(f"saving to {out_path}")
        if args.class_cond:
            np.savez(out_path, arr, label_arr)
        else:
            np.savez(out_path, arr)

    dist.barrier()
    logger.log("sampling complete")



if __name__ == "__main__":
    main()
