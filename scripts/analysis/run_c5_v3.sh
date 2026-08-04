#!/bin/bash
# C5 v3: full method table in one run. 6 methods x 4 prompts x 3 seeds, within-ASAP.
#   baselines : acc, aug, augplus(stronger)        | loss ablation: nosens, noinv | ours: contrastive
# Also computes pairwise rank-accuracy (RankValid_UNSEEN; different functional form, loss-independent).
# Local GPU, zero API. seed0 finishes first -> usable 1-seed preview of the whole table.
cd /disk/wys/AIforedu/wise-aes
for s in 0 1 2; do
  echo "######## C5 v3 seed $s (acc/aug/augplus/nosens/noinv/contrastive) ########"
  .venv/bin/python scripts/analysis/cvm_finetune_full.py --prompts 1,3,7,8 --clam 0.5 --seed "$s" \
      --out "logs/cvm_ft_v3_seed${s}.json"
done
echo ALL_V3_DONE
