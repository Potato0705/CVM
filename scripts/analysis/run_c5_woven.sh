#!/bin/bash
# C5 HELD-OUT TEST vs WOVEN (in-body) gaming -- AutoDL server (westd).
# Base = Qwen2.5-7B-Instruct (the paper's primary C5 base; Llama-3.1-8B not present on this host).
# Retrains acc + contrastive on APPEND persuasion, then evals Inv on HELD-OUT woven gaming
# (Sec.2 sec:filterable operators) + a length-matched woven-neutral control. Local GPU, zero API.
#
# Launch detached:  cd /root/autodl-tmp/AIforedu/wise-aes && nohup bash scripts/analysis/run_c5_woven.sh > logs/c5_woven_run.log 2>&1 &
set -e
cd /root/autodl-tmp/AIforedu/wise-aes
PY=/root/miniconda3/bin/python
MODEL=models/Qwen2.5-7B-Instruct
mkdir -p logs

echo "######## [1/2] C5-WOVEN smoke (P1, seed0, small) -- sanity: acc Inv_woven should be HIGH ########"
$PY scripts/analysis/c5_woven_holdout.py --model "$MODEL" --prompts 1 --seeds 0 --n-train 80 --n-test 30 \
    --epochs 2 --out logs/c5_woven_smoke.json

echo "######## [2/2] C5-WOVEN full (P1,P7 x seeds 0,1,2 x acc/contrastive, lam=0.5) ########"
$PY scripts/analysis/c5_woven_holdout.py --model "$MODEL" --prompts 1,7 --seeds 0,1,2 --clam 0.5 \
    --out logs/c5_woven_holdout.json
echo C5_WOVEN_DONE
