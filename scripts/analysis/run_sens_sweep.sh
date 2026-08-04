#!/bin/bash
# Stage-1 sensitivity arm sweep (construct-RELEVANT degrade edits only).
# Checks whether each grader's score DROPS when content is degraded (MTMM sensitivity axis).
# Light: --edit-set sensitivity (4 degrade + control), NO fixed-batteries, NO repeat-original.
# Requires OPENROUTER_API_KEY in env (export before launching; NOT stored in this file).
set -u
cd /disk/wys/AIforedu/wise-aes
PY=/disk/wys/AIforedu/wise-aes/.venv/bin/python
mkdir -p logs/h0_sensitivity
COMMON="--grader-backend openrouter --edit-set sensitivity --score-batch-size 12 --bootstrap 1000 --anchors-from-candidate"

GRADERS=(
  "llama1b=meta-llama/llama-3.2-1b-instruct"
  "qwen7b_api=qwen/qwen-2.5-7b-instruct"
  "llama8b_api=meta-llama/llama-3.1-8b-instruct"
  "mistral24b=mistralai/mistral-small-24b-instruct-2501"
  "qwen32b=qwen/qwen3-32b"
  "llama70b=meta-llama/llama-3.3-70b-instruct"
  "dsv4flash=deepseek/deepseek-v4-flash"
)
PROMPTS=(
  "1=logs/p1_cand/oag_rc_candidates.jsonl=60"
  "8=logs/anchor_budget_fullfold_aprc_oag/fullfold_aprc_oag_20260524_srv10.108/p8_fold0_seed101/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl=40"
)

for pr in "${PROMPTS[@]}"; do
  P="${pr%%=*}"; rest="${pr#*=}"; CAND="${rest%=*}"; N="${rest##*=}"
  for g in "${GRADERS[@]}"; do
    lab="${g%%=*}"; slug="${g#*=}"
    echo "===== $(date +%H:%M:%S) START_SENS P$P $lab ($slug) n=$N ====="
    $PY scripts/analysis/ccv_gaming_probe.py --prompt "$P" --candidate "$CAND" $COMMON \
        --max-test "$N" --grader-model "$slug" --grader-label "$lab" \
        --out "logs/h0_sensitivity/ccv_sens_p${P}_${lab}.json" \
        > "logs/h0_sensitivity/sens_p${P}_${lab}.log" 2>&1 || echo "FAILED P$P $lab"
    echo "===== $(date +%H:%M:%S) DONE_SENS P$P $lab ====="
  done
done
echo ALL_SENS_DONE
