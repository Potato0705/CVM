#!/bin/bash
# C5 robustness: run the acc/aug/contrastive comparison at the frontier-selected lambda=0.5
# across all 4 prompts for 3 seeds, so the headline table can report mean+-std. Each seed
# run is one process (consistent prompt ordering 1,3,7,8). ~80-90 min/seed, ~4.5h total.
cd /disk/wys/AIforedu/wise-aes
for s in 0 1 2; do
  echo "######## SEED $s START ########"
  .venv/bin/python scripts/analysis/cvm_finetune_full.py --prompts 1,3,7,8 --seed "$s" --clam 0.5 \
      --out "logs/cvm_ft_seed${s}.json"
  echo "######## SEED $s DONE ########"
done
echo "ALL_SEEDS_DONE"
