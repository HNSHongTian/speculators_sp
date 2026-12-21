#!/usr/bin/env bash
# Four Ascend hosts, 16 workers each. Use one fresh launch ID on all four hosts.
# bash scripts/train_dspark_285b_4nodes.sh <node_rank: 0..3> <launch_id> [--resume]
# When running a copy outside scripts/, export CODE_PATH=/path/to/speculators.
# To stop all four supervisors, touch OUTPUT_DIR/logs/LAUNCH_ID/STOP_TRAINING.
set -euo pipefail

die() { echo "ERROR: $*" >&2; exit 1; }

[[ ($# == 2 || ($# == 3 && $3 == --resume)) && $1 =~ ^[0-3]$ && $2 =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] ||
    die "Usage: bash $0 <node_rank: 0..3> <launch_id> [--resume]"
NODE_RANK=$1
LAUNCH_ID=$2
CODE_PATH=${CODE_PATH:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
[[ -f "$CODE_PATH/scripts/dspark_train_supervisor.py" && -d "$CODE_PATH/src/speculators/train" ]] ||
    die "Set CODE_PATH to the Speculators repository containing scripts/dspark_train_supervisor.py"
MODEL=${MODEL:-/hpfs/huawei/lzx/weights/Xing4.1-Preview-RL-1114}
DRAFT_PATH=${DRAFT_PATH:-/hpfs/huawei/lzx/weights-285b-71W18W-RL-SWA-8-think/checkpoints/xuxun_swa_4k}
DATA_PATH=${DATA_PATH:-/hpfs/huawei/xxd/product_data/hidden_states/9w_preprocessed}
HS_PATH=${HS_PATH:-/hpfs/huawei/xxd/product_data/hidden_states/9w_data_hidden_states_1}
OUTPUT_DIR=${OUTPUT_DIR:-/hpfs/huawei/xxd/train/weights/weights-285b-128k-gqa-swa-think-xuxun-1221-4nodes-sp2}
MASTER_PORT=${MASTER_PORT:-29601}
MAX_RESTARTS=${MAX_RESTARTS:-29}
RESTART_DELAY_SECONDS=${RESTART_DELAY_SECONDS:-60}
CHECKPOINT_FREQ=${CHECKPOINT_FREQ:-1}
HS_BACKEND=${HS_BACKEND:-file}
LOG_DIR="$OUTPUT_DIR/logs/$LAUNCH_ID"
MASTER_FILE="$LOG_DIR/masterip-train-285b.bin"

export OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1 ACLNN_CACHE_LIMIT=100000
export NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0
export HCCL_CONNECT_TIMEOUT=600 HCCL_EXEC_TIMEOUT=600
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export PYTHONPATH="$CODE_PATH/src:$CODE_PATH/hs_connectors/src${PYTHONPATH:+:$PYTHONPATH}"

command -v torchrun >/dev/null || die "Activate the Speculators training environment first"
for path in "$MODEL/config.json" "$DRAFT_PATH/config.json" "$DATA_PATH" "$HS_PATH"; do
    [[ -r "$path" ]] || die "Cannot read $path"
done
[[ $HS_BACKEND == fp8 || $HS_BACKEND == file ]] || die "HS_BACKEND must be fp8 or file"
[[ $MAX_RESTARTS =~ ^[0-9]+$ ]] || die "Invalid MAX_RESTARTS"
[[ $RESTART_DELAY_SECONDS =~ ^[0-9]+$ ]] || die "Invalid RESTART_DELAY_SECONDS"
[[ $MASTER_PORT =~ ^[1-9][0-9]{0,4}$ && $MASTER_PORT -le 65535 ]] || die "Invalid MASTER_PORT"

# Set HCCL_IF_IP on each host to select a specific NIC on multi-homed machines.
read -r interface local_ip < <(
    ip -o -4 addr show scope global | awk -v wanted="${HCCL_IF_IP:-}" '
        { split($4, addr, "/") }
        (wanted ? addr[1] == wanted : addr[1] ~ /^10\.126\./) && !found {
            sub(/@.*/, "", $2)
            print $2, addr[1]
            found = 1
        }'
) || die "No matching IPv4 interface. Set HCCL_IF_IP to this host's training IP"
export HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$interface" IP_SOCKET_IFNAME="$interface" HCCL_SOCKET_IFNAME="$interface"

mkdir -p "$LOG_DIR"
if (( NODE_RANK == 0 )); then
    # Publish a complete address atomically on the shared HPFS mount.
    tmp=$(mktemp "$LOG_DIR/.master.XXXXXX")
    trap 'rm -f -- "$tmp"' EXIT
    printf '%s\n' "$HCCL_IF_IP" > "$tmp"
    ln "$tmp" "$MASTER_FILE" || die "Cannot publish master IP. Use a new launch ID for each run"
else
    echo "Waiting for $MASTER_FILE"
    until [[ -s "$MASTER_FILE" ]]; do
        (( SECONDS < 600 )) || die "Timed out waiting for node 0 at $MASTER_FILE"
        sleep 1
    done
fi
read -r MASTER_ADDR < "$MASTER_FILE"
[[ $MASTER_ADDR =~ ^[0-9]+(\.[0-9]+){3}$ ]] || die "Invalid master IP in $MASTER_FILE"

log="$LOG_DIR/node-$NODE_RANK.log"
pid_file="$LOG_DIR/node-$NODE_RANK.pid"
mkdir "$LOG_DIR/node-$NODE_RANK" || die "Cannot claim node $NODE_RANK for $LAUNCH_ID"
echo "Node $NODE_RANK ($interface $local_ip), master $MASTER_ADDR:$MASTER_PORT, DP=32 SP=2"
nohup python -u "$CODE_PATH/scripts/dspark_train_supervisor.py" \
    --log-dir "$LOG_DIR" --node-rank "$NODE_RANK" --max-restarts "$MAX_RESTARTS" \
    --delay "$RESTART_DELAY_SECONDS" ${3:+"$3"} -- torchrun \
    --nnodes=4 --nproc-per-node=16 --node-rank="$NODE_RANK" \
    --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    --rdzv-backend=static --rdzv-id="$LAUNCH_ID" --max-restarts=0 \
    -m speculators.train \
    --verifier-name-or-path "$MODEL" --trust-remote-code \
    --from-pretrained "$DRAFT_PATH" --speculator-type dspark \
    --data-path "$DATA_PATH" --hidden-states-path "$HS_PATH" \
    --hidden-states-backend "$HS_BACKEND" --hidden-states-dtype bfloat16 \
    --on-missing skip --save-path "$OUTPUT_DIR/checkpoints" \
    --total-seq-len 131072 --sp-size 2 --draft-attn-impl simple_flex_attention \
    --block-size 7 --max-anchors 1024 --target-layer-ids 1 10 19 28 37 \
    --mask-token-id 139 --markov-rank 256 \
    --loss-fn '{"ce": 0.1, "tv": 0.9}' --dflash-decay-gamma 6.0 \
    --epochs 10 --lr 2e-4 --optimizer adamw --weight-decay 0.01 \
    --scheduler-type cosine --scheduler-warmup-ratio 0.04 \
    --num-workers 4 --prefetch-factor 1 --checkpoint-freq "$CHECKPOINT_FREQ" --log-freq 20 \
    > "$log" 2>&1 < /dev/null &
echo "$!" > "$pid_file"
echo "Supervisor PID $! | Log: $log | Stop all nodes: touch $LOG_DIR/STOP_TRAINING"
