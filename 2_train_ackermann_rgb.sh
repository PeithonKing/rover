#!/bin/bash
# Script 2: RGB CAMERA + ACKERMANN (2-value control) + PPO
export MUJOCO_GL="egl"

.venv/bin/python train_ppo.py \
    --workers 10 \
    --frames-per-batch 10240 \
    --vision-mode rgb \
    --control-mode ackermann \
    --total-timesteps 10000000
