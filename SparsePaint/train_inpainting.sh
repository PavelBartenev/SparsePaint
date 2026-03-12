#!/bin/bash

# === Parse arguments ===
PORT1=$1
GPU=$2



#=== Job 1: T1 ===
python train.py \
    --name MSFlair_10000iter_3d \
    --dataset-dir predefined_in_code \
    --batch-size 1 \
    --microbatch 1 \
    --image-size 128 \
    --log-dir logs/MSFlair_10000iter_3d \
    --gpu $GPU \
    --num-itr 10000 \
    --save-model-iter 9990 \
    --master-port $PORT1 \
    --corrupt inpaint > run_logs/output_MSFlair_10000iter_3d.log 2>&1

