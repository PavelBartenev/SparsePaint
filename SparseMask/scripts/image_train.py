import argparse
import yaml
import os

from improved_diffusion.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    args_to_dict,
    add_dict_to_argparser,
)
from improved_diffusion import dist_util, logger
from improved_diffusion.image_datasets import load_data
from improved_diffusion.resample import create_named_schedule_sampler
from improved_diffusion.train_util import TrainLoop

def create_argparser():
    defaults = dict(
        config=None,
        data_dir="",
        schedule_sampler="uniform",
        lr=1e-4,
        weight_decay=0.0,
        lr_anneal_steps=0,
        batch_size=1,
        microbatch=-1,
        ema_rate="0.9999",
        log_interval=10,
        save_interval=10000,
        resume_checkpoint="",
        use_fp16=False,
        fp16_scale_growth=1e-3,
        log_dir=None,
        device=None
    )
    defaults.update(model_and_diffusion_defaults())

    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)  # includes --config
    return parser

def parse_args_with_yaml():
    parser = create_argparser()

    # pass 1: only to get --config (don’t fail on other args yet)
    args_partial, _ = parser.parse_known_args()
    if args_partial.config:
        print('config found')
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
    print(sum(p.numel() for p in model.parameters()))
    model.to(dist_util.dev(device=args.device))
    schedule_sampler = create_named_schedule_sampler(args.schedule_sampler, diffusion)

    logger.log("creating data loader...")
    data = load_data(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        image_size=tuple(args.image_size),
        class_cond=args.class_cond,
        use_sdf=args.use_sdf,
        use_coord_grid=args.use_coord_grid
    )

    logger.log("training...")
    TrainLoop(
        model=model,
        diffusion=diffusion,
        data=data,
        batch_size=args.batch_size,
        microbatch=args.microbatch,
        lr=args.lr,
        ema_rate=args.ema_rate,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        resume_checkpoint=args.resume_checkpoint,
        use_fp16=args.use_fp16,
        fp16_scale_growth=args.fp16_scale_growth,
        schedule_sampler=schedule_sampler,
        weight_decay=args.weight_decay,
        lr_anneal_steps=args.lr_anneal_steps,
        image_cond=args.image_cond,
    ).run_loop()

if __name__ == "__main__":
    main()
