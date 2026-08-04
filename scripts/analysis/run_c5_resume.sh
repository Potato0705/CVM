#!/bin/bash
# seed0's python is still running (its driver was killed); wait for it to finish, then run seeds 1,2.
# Appends ALL_V3_DONE to c5_v3.log on completion. 6-method default (matches seed0).
cd /disk/wys/AIforedu/wise-aes
while ps -eo cmd | grep -q 'cvm_finetune_ful[l]'; do sleep 60; done
for s in 1 2; do
  echo "######## C5 v3 seed $s (resume) ########"
  .venv/bin/python scripts/analysis/cvm_finetune_full.py --prompts 1,3,7,8 --clam 0.5 --seed "$s" \
      --out "logs/cvm_ft_v3_seed${s}.json"
done
echo ALL_V3_DONE
