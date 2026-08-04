#!/bin/bash
# Clean + relaunch the two reasoning-grader sweeps with a raised hard timeout
# (CALL_LLM_HARD) so slow reasoning models don't fall back to median on timeout.
# Run detached:  nohup env OPENROUTER_API_KEY=sk-or-... bash scripts/analysis/relaunch_reasoning.sh &
set -u
cd /disk/wys/AIforedu/wise-aes
pkill -9 -f 'qwen[0-9]*b_thin[k]' 2>/dev/null
sleep 2
rm -f logs/ccfa_sweep/p*/ccv_p*_qwen32b_think.json  logs/ccfa_sweep/p*/ccv_p*_qwen32b_think.log
rm -f logs/ccfa_sweep/p*/ccv_p*_qwen235b_think.json logs/ccfa_sweep/p*/ccv_p*_qwen235b_think.log

# qwen3-32b thinking (controlled vs the existing qwen32b:no-think): fast, batch 4, hard 120
nohup env CALL_LLM_HARD=120 CALL_LLM_SOFT=60 OPENROUTER_API_KEY="${OPENROUTER_API_KEY}" \
  bash scripts/analysis/sweep_extra_grader.sh qwen32b_think qwen/qwen3-32b 60 4 \
  > logs/ccfa_sweep/runner_32.log 2>&1 &

# qwen3-235b-a22b thinking (near-frontier open reasoning): slow, batch 2, hard 200
nohup env CALL_LLM_HARD=200 CALL_LLM_SOFT=120 OPENROUTER_API_KEY="${OPENROUTER_API_KEY}" \
  bash scripts/analysis/sweep_extra_grader.sh qwen235b_think qwen/qwen3-235b-a22b-thinking-2507 60 2 \
  > logs/ccfa_sweep/runner_235.log 2>&1 &

echo "RELAUNCHED qwen32b_think + qwen235b_think at $(date +%H:%M:%S)"
