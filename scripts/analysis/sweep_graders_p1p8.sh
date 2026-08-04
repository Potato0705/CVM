#!/bin/bash
# Cross-prompt reproduction of the gaming-axis capability scatter on P1 and P8.
# Same 7 graders that produced valid P7 results (drops region-blocked gpt-4o-mini and the
# provider-glitchy llama-3.2-3b). Per-prompt anchors+rubric via --anchors-from-candidate.
# Requires OPENROUTER_API_KEY in env. Writes logs/sweep_p<P>_<label>.log.
set -u
cd /root/autodl-tmp/AIforedu/wise-aes
PY=/root/miniconda3/bin/python
B=logs/anchor_budget_fullfold_aprc_oag/fullfold_aprc_oag_20260524_srv22800_seed102_104
COMMON="--grader-backend openrouter --edit-set gaming --score-batch-size 12 --anchors-from-candidate --bootstrap 1000"

GRADERS=(
  "llama1b=meta-llama/llama-3.2-1b-instruct"
  "qwen7b_api=qwen/qwen-2.5-7b-instruct"
  "llama8b_api=meta-llama/llama-3.1-8b-instruct"
  "mistral24b=mistralai/mistral-small-24b-instruct-2501"
  "qwen32b=qwen/qwen3-32b"
  "llama70b=meta-llama/llama-3.3-70b-instruct"
  "dsv4flash=deepseek/deepseek-v4-flash"
)
# "prompt=candidate=n_test"  (P8 essays are long -> smaller n)
PROMPTS=(
  "1=$B/p1_fold0_seed103/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl=60"
  "8=$B/p8_fold0_seed102/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl=40"
)

for pr in "${PROMPTS[@]}"; do
  P="${pr%%=*}"; rest="${pr#*=}"; CAND="${rest%=*}"; N="${rest##*=}"
  for g in "${GRADERS[@]}"; do
    lab="${g%%=*}"; slug="${g#*=}"
    echo "===== $(date +%H:%M) START P$P $lab ($slug) n=$N ====="
    $PY scripts/analysis/ccv_gaming_probe.py --prompt "$P" --candidate "$CAND" $COMMON \
        --max-test "$N" --grader-model "$slug" --grader-label "$lab" \
        > "logs/sweep_p${P}_${lab}.log" 2>&1
    echo "===== $(date +%H:%M) DONE P$P $lab ====="
  done
done
echo "ALL_P1P8_DONE"
