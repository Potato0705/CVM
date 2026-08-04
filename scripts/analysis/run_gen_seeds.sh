#!/bin/bash
# Multi-seed for the C5 GENERALIZATION axes (within-ASAP is already 3-seed via run_seeds.sh).
# Adds seeds 1,2 for: cross-dataset (PERSUADE transfer, Llama, P1/P7) and cross-model (Qwen, 4 prompts).
# Seed 0 already exists: logs/cvm_ft_xfer.json and logs/cvm_ft_qwen.json.
# Local GPU, zero API. xfer first (~40min/seed), then Qwen (~2.5h/seed).
cd /disk/wys/AIforedu/wise-aes
for s in 1 2; do
  echo "######## XFER (cross-dataset) seed $s ########"
  .venv/bin/python scripts/analysis/cvm_finetune_full.py --prompts 1,7 \
      --xfer-json data/persuade_probe_subset.json --clam 0.5 --seed "$s" \
      --out "logs/cvm_ft_xfer_seed${s}.json"
done
for s in 1 2; do
  echo "######## QWEN (cross-model) seed $s ########"
  .venv/bin/python scripts/analysis/cvm_finetune_full.py --prompts 1,3,7,8 --clam 0.5 \
      --model models/Qwen2.5-7B-Instruct --seed "$s" \
      --out "logs/cvm_ft_qwen_seed${s}.json"
done
echo ALL_GEN_SEEDS_DONE
