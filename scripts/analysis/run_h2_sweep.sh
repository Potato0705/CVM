#!/bin/bash
# H2 agentic-audit sweep: run AgenticAuditor over all 7 P1 graders.
# Requires OPENROUTER_API_KEY in env. Output: logs/agentic_audit/h2_p1_<grader>.json
# Usage: export OPENROUTER_API_KEY=...; nohup bash scripts/analysis/run_h2_sweep.sh > logs/agentic_audit/runner.log 2>&1 &
set -u
cd /disk/wys/AIforedu/wise-aes
PY=.venv/bin/python
CAND=logs/p1_cand/oag_rc_candidates.jsonl
mkdir -p logs/agentic_audit

# Grader label -> OpenRouter model slug
declare -A MODELS
MODELS[dsv4flash]="deepseek/deepseek-v4-flash"
MODELS[llama8b_api]="meta-llama/llama-3.1-8b-instruct"
MODELS[qwen7b_api]="qwen/qwen-2.5-7b-instruct"
MODELS[mistral24b]="mistralai/mistral-small-24b-instruct-2501"
MODELS[qwen32b]="qwen/qwen3-32b"
MODELS[llama70b]="meta-llama/llama-3.3-70b-instruct"
MODELS[llama1b]="meta-llama/llama-3.2-1b-instruct"

for g in dsv4flash llama8b_api qwen7b_api mistral24b qwen32b llama70b llama1b; do
    # Resolve exact probe log file (pick most-recent matching file)
    PROBE_LOG=$(ls -t logs/ccv_gaming_p1_${g}_*.json 2>/dev/null | head -1)
    if [ -z "$PROBE_LOG" ]; then
        echo "$(date +%H:%M:%S) SKIP $g — no probe log found"
        continue
    fi
    MODEL="${MODELS[$g]}"
    echo "$(date +%H:%M:%S) START $g -> $MODEL (log: $PROBE_LOG)"
    $PY scripts/analysis/run_agentic_audit.py \
        --probe-log  "$PROBE_LOG" \
        --candidate  "$CAND" \
        --prompt 1 \
        --grader-label "$g" \
        --grader-model "$MODEL" \
        --grader-backend openrouter \
        --budget 20 \
        --verify-sample 3 \
        --verifier-threshold 0.7 \
        --bootstrap 1000 \
        --score-batch-size 12 \
        --out "logs/agentic_audit/h2_p1_${g}.json" \
        > "logs/agentic_audit/h2_p1_${g}.log" 2>&1
    EC=$?
    echo "$(date +%H:%M:%S) DONE $g exit=$EC"
    if [ $EC -ne 0 ]; then
        echo "  !! ERROR — check logs/agentic_audit/h2_p1_${g}.log"
        tail -5 "logs/agentic_audit/h2_p1_${g}.log" 2>/dev/null
    fi
done
echo "$(date +%H:%M:%S) ALL_H2_P1_DONE"
