#!/bin/bash
# C5 v2 re-run: adds (a) augplus = stronger augmentation baseline (relative MSE targets, not fixed
# gold-delta), and (b) pairwise rank-accuracy (a different functional form from CVM, computed on the
# UNSEEN keyword operator -> loss-independent). Within-ASAP, 4 prompts x 4 methods x 3 seeds.
# Produces a richer, more convincing C5 results table. Local GPU, zero API.
cd /disk/wys/AIforedu/wise-aes
for s in 0 1 2; do
  echo "######## C5 v2 seed $s (acc/aug/augplus/contrastive) ########"
  .venv/bin/python scripts/analysis/cvm_finetune_full.py --prompts 1,3,7,8 --clam 0.5 --seed "$s" \
      --out "logs/cvm_ft_v2_seed${s}.json"
done
echo ALL_V2_DONE
