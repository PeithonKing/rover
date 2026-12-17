#!/bin/bash
# Script 3: DEPTHMAP CAMERA + ACKERMANN (2-value control) + PPO
export MUJOCO_GL="egl"

.venv/bin/python train_ppo.py \
    --workers 10 \
    --frames-per-batch 10240 \
    --vision-mode depthmap \
    --control-mode ackermann \
    --total-timesteps 10000000
