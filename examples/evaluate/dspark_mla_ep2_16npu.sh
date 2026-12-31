#!/usr/bin/env bash
# Eight independent EP2 jobs. Run from the repository with bash or nohup.
set -euo pipefail

CODE_ROOT="${CODE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
MODEL="${MODEL:-/hpfs/nlp/yangzhihao/ckpts/TeleChat4-29B/29b_12.05T_wodsa_id20_s3_256k_8_260903_1000_final_hf}"
DRAFT="${DRAFT:-/hpfs/huawei-2607/shangxt/Telecom-29B/open_perfect_80w_no_thinking_full_vocab_1126_32_96_b7_mla_swa_1126/checkpoints/9}"
DATA_DIR="${DATA_DIR:-/hpfs/huawei/zwj/evaldata_total}"
DATA_DIR="$(cd "$DATA_DIR" && pwd)"
OUTPUT_ROOT="${OUTPUT_ROOT:-$CODE_ROOT/eval_results/mla_swa_ep2_$(date +%Y%m%d_%H%M%S)_$$}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
ENTRY="$CODE_ROOT/xingchen4_eval_ep/evaluate_ep.py"

export PYTHONPATH="$CODE_ROOT/src:$CODE_ROOT/hs_connectors/src:$CODE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OMP_PROC_BIND=false
unset LOCAL_RANK RANK WORLD_SIZE HCCL_BUFFSIZE HCCL_OP_EXPANSION_MODE

datasets=(gsm8k,math500 humaneval mbpp aime25 alpaca arena-hard-v2 mt-bench livecodebench)
command -v torchrun >/dev/null
for path in "$ENTRY" "$MODEL/config.json" "$DRAFT/config.json"; do
    [[ -r "$path" ]] || { echo "Cannot read $path" >&2; exit 1; }
done
for group in "${datasets[@]}"; do
    IFS=, read -ra names <<< "$group"
    for name in "${names[@]}"; do
        path="$DATA_DIR/$name.jsonl"
        [[ -r "$path" && -s "$path" ]] || { echo "Missing or empty $path" >&2; exit 1; }
    done
done

mkdir -p "$OUTPUT_ROOT"
mkdir "$OUTPUT_ROOT/logs"
# All local workers share one CPU staging slot. Evaluation remains parallel.
export DSPARK_EP_LOAD_LOCK="$(mktemp "${TMPDIR:-/tmp}/dspark_ep_load.XXXXXXXX")"
trap 'rm -f -- "$DSPARK_EP_LOAD_LOCK"' EXIT
echo "Results: $OUTPUT_ROOT"
pids=()
trap 'trap - INT TERM; for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done; wait || true; exit 130' INT TERM
for i in "${!datasets[@]}"; do
    devices="$((2*i)),$((2*i+1))"
    group="${datasets[i]}"
    name="${group//,/_}"
    log="$OUTPUT_ROOT/logs/$name.log"
    # Exact paths avoid matching another JSONL with the same stem in a subdirectory.
    files="$DATA_DIR/${group%%,*}.jsonl"
    if [[ "$group" == *,* ]]; then files+=",$DATA_DIR/${group##*,}.jsonl"; fi
    ASCEND_RT_VISIBLE_DEVICES="$devices" torchrun \
        --standalone --nnodes=1 --nproc-per-node=2 \
        "$ENTRY" \
        --verifier-model "$MODEL" --draft-model "$DRAFT" \
        --datasets-root "$DATA_DIR" --datasets "$files" \
        --output-dir "$OUTPUT_ROOT/$name" --expert-parallel-size 2 \
        --max-samples 500 --seed 980406 --max-new-tokens "$MAX_NEW_TOKENS" \
        --temperature 0 --enable-thinking true --raw-prompt-mode chat_template \
        --dtype bfloat16 --draft-attn-impl sdpa \
        --skip-artifacts --log-every 1 --trust-remote-code --local-files-only \
        > "$log" 2>&1 < /dev/null &
    pids+=("$!")
    echo "$!" > "$OUTPUT_ROOT/logs/$name.pid"
    echo "NPU $devices  $group  PID=$!  $log"
done

failed=0
for i in "${!datasets[@]}"; do
    if ! wait "${pids[i]}"; then
        echo "Failed: ${datasets[i]} (see $OUTPUT_ROOT/logs)" >&2
        failed=1
    fi
    unset 'pids[i]'
done
trap - INT TERM
(( failed == 0 )) || exit 1

python3 - "$OUTPUT_ROOT" "${datasets[@]}" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for group in sys.argv[2:]:
    path = root / group.replace(",", "_") / "summary.json"
    results = json.loads(path.read_text(encoding="utf-8"))
    if sorted(r["dataset"] for r in results) != sorted(group.split(",")):
        raise SystemExit(f"Unexpected datasets in {path}")
    rows.extend(results)
with (root / "summary.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for row in rows:
    print(f"{row['dataset']:16} n={row['num_requests']} AL={row['acceptance_length']:.4f}")
print(root / "summary.csv")
PY
