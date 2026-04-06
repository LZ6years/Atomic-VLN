# python vla-scripts/finetune_uav.py \
#   --vla_path /home/Newdisk/wzq/UAV-Flow-main/model/openvla \
#   --data_root_dir /home/Newdisk/wzq/UAV-Flow-main/dataset/train-data \
#   --run_root_dir /home/Newdisk/wzq/UAV-Flow-main/UAV-Finetune \
#   --adapter_tmp_dir /home/Newdisk/wzq/UAV-Flow-main/UAV-Finetune/adapter-tmp \
#   --lora_rank 2 \
#   --batch_size 1 \
#   --grad_accumulation_steps 1 \
#   --learning_rate 5e-4 \
#   --image_aug False \
#   --wandb_project openvla \
#   --wandb_entity lz6years3915-hohai-university \
#   --save_steps 20000


torchrun --standalone --nnodes 1 --nproc-per-node 1 vla-scripts/finetune_uav.py \
  --vla_path /home/Newdisk/wzq/UAV-Flow-main/model/openvla \
  --data_root_dir /home/Newdisk/wzq/UAV-Flow-main/dataset/train-data \
  --run_root_dir /home/Newdisk/wzq/UAV-Flow-main/UAV-Finetune \
  --adapter_tmp_dir /home/Newdisk/wzq/UAV-Flow-main/UAV-Finetune/adapter-tmp\
  --lora_rank 1 \
  --batch_size 1 \
  --grad_accumulation_steps 1 \
  --learning_rate 1e-4 \
  --image_aug False \
  --wandb_project openvla \
  --wandb_entity lz6years3915-hohai-university \
  --save_steps 20000