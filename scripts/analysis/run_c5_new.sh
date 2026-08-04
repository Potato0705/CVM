#!/bin/bash
# Only the genuinely-new methods (reuse existing 3-seed acc/aug/contrastive from cvm_ft_seed*.json):
#   augplus (stronger baseline) + nosens/noinv (loss ablation). 3 methods x 4 prompts x 3 seeds.
# GPU is shared with another user -> ~2x slow; seed0 finishes first (~6h) = a usable 1-seed preview.
cd /disk/wys/AIforedu/wise-aes
for s in 0 1 2; do
  echo "######## C5 NEW seed $s (augplus/nosens/noinv) ########"
  .venv/bin/python scripts/analysis/cvm_finetune_full.py --prompts 1,3,7,8 --clam 0.5 --seed "$s" \
      --methods augplus,nosens,noinv --out "logs/cvm_ft_new_seed${s}.json"
done
echo ALL_NEW_DONE
