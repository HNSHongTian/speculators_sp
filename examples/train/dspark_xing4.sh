#!/usr/bin/env bash
# Run from this checkout. Supply MODEL, DATA_PATH and a distinct SAVE_PATH per run.
# bash examples/train/dspark_xing4.sh 3 --dry-run
# bash examples/train/dspark_xing4.sh 5 --vllm-endpoint http://host:8000/v1 --on-missing generate
# bash examples/train/dspark_xing4.sh 5 --from-pretrained /path/to/three --dry-run
set -euo pipefail
: "${MODEL:?Xing4 verifier directory}" "${DATA_PATH:?Arrow dataset}" "${SAVE_PATH:?New output directory}"
case "${1:-}" in
    3) layers=(19 28 37) ;;
    5) layers=(0 1 19 28 37) ;;
    *) echo "Usage: bash $0 {3|5} [additional training flags]" >&2; exit 2 ;;
esac
shift
root="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$root/src:$root/hs_connectors/src${PYTHONPATH:+:$PYTHONPATH}"
launcher=(python)
if (( ${NPROC_PER_NODE:-1} > 1 )); then
    launcher=(torchrun --standalone --nproc-per-node "$NPROC_PER_NODE")
fi
# The verifier service or offline cache must supply exactly these three HS in order.
# Expansion takes the window and auxiliary layer IDs from the three-layer checkpoint.
exec "${launcher[@]}" -m speculators.train \
    --speculator-type dspark --verifier-name-or-path "$MODEL" --trust-remote-code \
    --data-path "$DATA_PATH" --save-path "$SAVE_PATH" \
    --xing4-init-layer-ids "${layers[@]}" --target-layer-ids 19 28 37 \
    --draft-attn-impl sdpa --sp-size 1 --mask-token-id 139 \
    --block-size 7 --max-anchors 32 --markov-rank 256 --total-seq-len 4096 \
    --hidden-states-dtype bfloat16 --loss-implementation eager \
    --loss-fn '{"ce": 0.1, "tv": 0.9}' --lr 6e-5 --epochs 1 \
    --num-workers 2 --prefetch-factor 1 "$@"
