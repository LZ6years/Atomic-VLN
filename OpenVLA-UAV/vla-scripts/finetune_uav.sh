# python vla-scripts/finetune_uav.py \
#   --vla_path /home/Newdisk/wzq/data/UAV-Flow-main/model/openvla \
#   --data_root_dir /home/Newdisk/wzq/data/UAV-Flow-main/dataset/train-data \
#   --run_root_dir /home/Newdisk/wzq/data/UAV-Flow-main/UAV-Finetune \
#   --adapter_tmp_dir /home/Newdisk/wzq/data/UAV-Flow-main/UAV-Finetune/adapter-tmp\
#   --lora_rank 1 \
#   --batch_size 1 \
#   --grad_accumulation_steps 1 \
#   --learning_rate 5e-4 \
#   --image_aug False \
#   --wandb_project openvla \
#   --wandb_entity lz6years3915-hohai-university \
#   --save_steps 20000


CUDA_VISIBLE_DEVICES=2,3 torchrun --standalone --nnodes 1 --nproc-per-node 2 vla-scripts/finetune_uav.py \
  --vla_path /home/Newdisk/wzq/data/UAV-Flow-main/UAV-Finetune/openvla+b16+lr-0.0001+lora-r64+a128+dropout-0.05--100000_chkpt \
  --data_root_dir /home/Newdisk/wzq/data/UAV-Flow-main/dataset/train-data \
  --run_root_dir /home/Newdisk/wzq/data/UAV-Flow-main/UAV-Finetune \
  --adapter_tmp_dir /home/Newdisk/wzq/data/UAV-Flow-main/UAV-Finetune/adapter-tmp\
  --lora_rank 64 \
  --lora_alpha 128 \
  --lora_dropout 0.05 \
  --batch_size 2 \
  --grad_accumulation_steps 4 \
  --learning_rate 2e-4 \
  --weight_decay 0.03 \
  --warmup_ratio 0.05 \
  --max_steps 100000 \
  --image_aug False \
  --wandb_project openvla \
  --wandb_entity lz6years3915-hohai-university \
  --save_steps 50000
