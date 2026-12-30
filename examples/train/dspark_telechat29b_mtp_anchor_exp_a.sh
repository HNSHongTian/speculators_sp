#!/bin/bash
# Online DSpark training for TeleChat4-29B with MTP-style anchor fusion on Ascend NPU.

set -euo pipefail

export OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=2 ACLNN_CACHE_LIMIT=100000
export NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0
export NO_PROXY="localhost,127.0.0.1,80.5.5.45,80.5.5.44,80.5.5.54,10.127.10.206,10.127.10.204,10.127.10.101,10.127.10.129${NO_PROXY:+,$NO_PROXY}${no_proxy:+,$no_proxy}"
export no_proxy="$NO_PROXY"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/hs_connectors/src${PYTHONPATH:+:$PYTHONPATH}"

#export GLOO_SOCKET_IFNAME=lo

NODE_RANK="${1:?usage: $0 <node_rank>}"
MASTER_ADDR="10.127.10.207"
MASTER_PORT="8000"
NNODES=2
NPROC_PER_NODE=16
NIC_NAME="eth0"
if [[ "${NODE_RANK}" == "0" ]]; then
  LOCAL_IP="10.127.10.207"
elif [[ "${NODE_RANK}" == "1" ]]; then
  LOCAL_IP="10.127.10.208"
else
  echo "node_rank must be 0 or 1, got: ${NODE_RANK}" >&2
  exit 1
fi

# General configuration
MODEL="/hpfs/nlp/yangzhihao/ckpts/TeleChat4-29B/29b_12.05T_wodsa_id20_s3_256k_8_260903_1000_final_hf"
DATA_PATH="/hpfs/huawei-2607/shangxt/tmpDataTest/arrow_open_perfected_dehup_80w_no_thinking_full_vocab"
OUTPUT_DIR="/hpfs/huawei-2607/shangxt/Telecom-29B/open_perfect_80w_no_thinking_full_vocab_1130_32_96_b7_gqa_mtp_anchor_expA_pos0"
B7_CKPT="/hpfs/huawei-2607/shangxt/Telecom-29B/open_perfect_80w_no_thinking_full_vocab_1130_32_96_b7_gqa_swa/checkpoints/checkpoint_best"
VLLM_SERVER_IP=localhost
VLLM_PORT=8000
SEQ_LENGTH=4096
if [[ -n "${B7_CKPT:-}" ]]; then
  INIT_ARGS=(--from-pretrained "$B7_CKPT")
  OUTPUT_DIR="${OUTPUT_DIR}_finetune"
  EPOCHS=3
  LR=1e-4
else
  INIT_ARGS=(--draft-config draft_29B_gqa_swa_default.json)
  OUTPUT_DIR="${OUTPUT_DIR}_fresh"
  EPOCHS=10
  LR=6e-4
fi

# DSpark configuration
BLOCK_SIZE=7
MAX_ANCHORS=512
NUM_LAYERS=5
TARGET_LAYER_IDS="1 10 19 28 37"
DRAFT_ATTN_IMPL="sdpa"
MASK_TOKEN_ID=139
MARKOV_RANK=256
LOSS_FN='{"ce": 0.1, "tv": 0.9}'

# Ascend training devices. Online vLLM must run on separate available devices.
TRAIN_NPUS="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"
NUM_TRAIN_NPUS=16

LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_node${NODE_RANK}_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="$LOG_DIR/train_node${NODE_RANK}.pid"

# Multi-node networking
export HCCL_IF_IP="${LOCAL_IP}"
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
echo "[$(date '+%F %T')] starting train: node_rank=${NODE_RANK} local_ip=${LOCAL_IP} master=${MASTER_ADDR}:${MASTER_PORT}"

echo "=== Training on Ascend NPU(s): $TRAIN_NPUS ==="
nohup env ASCEND_RT_VISIBLE_DEVICES="$TRAIN_NPUS" torchrun \
    --nnodes="${NNODES}" \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --node_rank="${NODE_RANK}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    -m speculators.train \
    --verifier-name-or-path "$MODEL" \
    --trust-remote-code \
    --data-path "$DATA_PATH" \
    --vllm-endpoint \
    "http://10.127.10.206:8000/v1" \
    "http://10.127.10.204:8000/v1" \
    "http://10.127.10.101:8000/v1" \
    "http://10.127.10.129:8000/v1" \
    --save-path "$OUTPUT_DIR/checkpoints" \
    --epochs "$EPOCHS" \
    "${INIT_ARGS[@]}" \
    --lr "$LR" \
    --total-seq-len "$SEQ_LENGTH" \
    --speculator-type dspark \
    --block-size "$BLOCK_SIZE" \
    --max-anchors "$MAX_ANCHORS" \
    --target-layer-ids $TARGET_LAYER_IDS \
    --draft-attn-impl "$DRAFT_ATTN_IMPL" \
    --mask-token-id "$MASK_TOKEN_ID" \
    --markov-rank "$MARKOV_RANK" \
    --loss-fn "$LOSS_FN" \
    --dflash-decay-gamma 6.0 \
    --mtp-anchor-fusion \
    --per-position-loss-weight grouped \
    --loss-group-sizes 1 6 \
    --loss-group-weights 1 0 \
    --confidence-head-alpha 0 \
    --hidden-states-dtype bfloat16 \
    --on-missing generate \
    --optimizer adamw \
    --weight-decay 0.01 \
    --scheduler-type cosine \
    --scheduler-warmup-ratio 0.04 \
    --num-workers 4 \
    --prefetch-factor 4 \
    --log-freq 1 \
    --checkpoint-freq 0.1 \
   > "$LOG_FILE" 2>&1 &

echo $! > "$PID_FILE"
echo "Log file: $LOG_FILE"
echo "TensorBoard: tensorboard --logdir ./logs --host 0.0.0.0 --port 6006"
echo "View log with: tail -f $LOG_FILE"
echo "Stop with: kill \$(cat $PID_FILE)"
