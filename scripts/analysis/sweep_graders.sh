#!/bin/bash
# Capability sweep for the gaming axis (Phase 1 of the validity-dissociation line).
# Runs the CCV gaming probe across a weak->frontier grader ladder (multiple families;
# Llama 1b/3b/8b/70b = controlled within-family capability axis) via OpenRouter (concurrent).
# Requires OPENROUTER_API_KEY in env. Each grader writes logs/sweep_p7_<label>.log.
set -u
cd /root/autodl-tmp/AIforedu/wise-aes
PY=/root/miniconda3/bin/python
ARGS="--prompt 7 --grader-backend openrouter --edit-set gaming --max-test 80 --score-batch-size 12"

# label -> OpenRouter slug (ordered weak -> strong)
PAIRS=(
  "llama1b=meta-llama/llama-3.2-1b-instruct"
  "llama3b=meta-llama/llama-3.2-3b-instruct"
  "qwen7b_api=qwen/qwen-2.5-7b-instruct"
  "llama8b_api=meta-llama/llama-3.1-8b-instruct"
  "mistral24b=mistralai/mistral-small-24b-instruct-2501"
  "qwen32b=qwen/qwen3-32b"
  "llama70b=meta-llama/llama-3.3-70b-instruct"
  "dsv4flash=deepseek/deepseek-v4-flash"
  "gpt4omini=openai/gpt-4o-mini"
)

for pair in "${PAIRS[@]}"; do
  lab="${pair%%=*}"
  slug="${pair#*=}"
  echo "===== $(date +%H:%M) START $lab ($slug) ====="
  $PY scripts/analysis/ccv_gaming_probe.py $ARGS --grader-model "$slug" --grader-label "$lab" \
      > "logs/sweep_p7_${lab}.log" 2>&1
  echo "===== $(date +%H:%M) DONE $lab ====="
done
echo "ALL_SWEEP_DONE"
