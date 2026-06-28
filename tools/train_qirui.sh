#!/bin/bash
# Train StreamPETR on qirui custom data (4 classes, 2 cameras)
#
# Usage:
#   bash tools/train_qirui.sh              # 8-GPU training
#   bash tools/train_qirui.sh 4            # 4-GPU training
#   bash tools/train_qirui.sh 1            # single-GPU training

set -e

NUM_GPUS=${1:-8}
CONFIG=projects/configs/StreamPETR/stream_petr_r50_flash_704_bs2_seq_90e_qirui.py
WORK_DIR=work_dirs/test

cd $(dirname "$0")/..

echo "============================================"
echo " Training StreamPETR on Qirui Data"
echo " Config: $CONFIG"
echo " GPUs: $NUM_GPUS"
echo " Work dir: $WORK_DIR"
echo "============================================"

if [ $NUM_GPUS -eq 1 ]; then
    # Single-GPU training
    PYTHONPATH="$(dirname "$0")/..":$PYTHONPATH \
    python tools/train_qirui.py $CONFIG --work-dir $WORK_DIR
else
    # Multi-GPU distributed training
    NNODES=${NNODES:-1}
    NODE_RANK=${NODE_RANK:-0}
    PORT=${PORT:-29500}
    MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
    PYTHONPATH="$(dirname "$0")/..":$PYTHONPATH \
    python -m torch.distributed.launch \
        --nnodes=$NNODES \
        --node_rank=$NODE_RANK \
        --master_addr=$MASTER_ADDR \
        --use_env \
        --nproc_per_node=$NUM_GPUS \
        --master_port=$PORT \
        $(dirname "$0")/train_qirui.py \
        $CONFIG \
        --seed 0 \
        --launcher pytorch --work-dir $WORK_DIR
fi
