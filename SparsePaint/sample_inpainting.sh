#!/bin/bash

# === Parse arguments ===
PORT1=$1
GPU=$2


# === Job 1: T1 ===

python sample.py \
    --ckpt MSFlair_5300iter_3d \
    --batch-size 1 \
    --gpu-id $GPU \
    --master-port $PORT1 \
    --image-size 128 \
    --train-val train \
    --split-id 0 \
    --partition healthy_mri_copied_masks > run_logs/output_MSFlairGeneration_healthy_mri_copied_masks_3d.log 2>&1
