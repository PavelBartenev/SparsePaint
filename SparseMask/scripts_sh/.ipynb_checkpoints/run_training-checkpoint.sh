python ./scripts/image_train.py \
--data_dir /workspace/MSLesSeg_data/MSLesSeg_Dataset/train
--batch_size 1 \
--image_size 160 \
--predict_xstart True \
--image_cond True \
#--use_bce False \
--in_channels 2 \
--dims 3 \
--log_dir /workspace/MS-project/masks-generation/improved-diffusion/run_logs/53000_itr_mse \
--use_fp16 True \
--lr_anneal_steps 53000 #number of training iterations (1000 epochs)
--log_interval 100
