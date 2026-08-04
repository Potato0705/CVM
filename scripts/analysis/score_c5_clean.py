#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Score the CLEAN fold-0 test essays with the C5 (contrastive) grader AND the acc-only grader, and
dump per-essay clean scores keyed by essay_id -- the model side of the C5-output human validation.
Reuses cvm_finetune_full's train/score functions (so the trained grader is identical to the paper's).
GPU; run on the server.  Output: logs/c5_clean_scores/p{P}.json = {"acc":{eid:score01}, "contrastive":{eid:score01}}.

Run (server):  /root/miniconda3/bin/python scripts/analysis/score_c5_clean.py --prompts 1 7 --n-test 30 \
                 --n-train 500 --epochs 6 --seed 0 --clam 0.1 --model models/Qwen2.5-7B-Instruct
"""
import os, sys, json, argparse, random
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cvm_finetune_full as cf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=int, nargs="+", default=[1, 7])
    ap.add_argument("--n-train", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--maxlen", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clam", type=float, default=0.1)
    ap.add_argument("--model", default="models/Qwen2.5-7B-Instruct")
    a = ap.parse_args()
    if a.model:
        cf.MODEL = a.model
    device = "cuda"; torch.manual_seed(a.seed); random.seed(a.seed)
    tok = cf.AutoTokenizer.from_pretrained(cf.MODEL); tok.pad_token = tok.eos_token
    os.makedirs("logs/c5_clean_scores", exist_ok=True)
    for P in a.prompts:
        data, test, rng, valset = cf.build(P, a.n_train, a.n_test, train_op="persuasion", train_deg="truncate")
        clean_texts = [it["clean"] for it in test]
        ids = [int(it["essay_id"]) for it in test]
        out = {}
        for method in ("acc", "contrastive"):
            lam = a.clam if method == "contrastive" else 0.0
            ve = (valset[0], valset[1], rng[0], rng[1])
            print(f"[c5-clean] P{P} training {method} ...", flush=True)
            m, _ = cf.train(method, data, a.epochs, device, tok, a.maxlen, lam=lam, val_eval=ve)
            m.eval()
            sc = cf.score_many(m, tok, clean_texts, device, a.maxlen)   # sigmoid scores in [0,1]
            out[method] = {str(eid): float(s) for eid, s in zip(ids, sc)}
            del m; torch.cuda.empty_cache()
            print(f"[c5-clean] P{P} {method}: scored {len(ids)} clean essays", flush=True)
        json.dump(out, open(f"logs/c5_clean_scores/p{P}.json", "w"), indent=2)
        print(f"[c5-clean] wrote logs/c5_clean_scores/p{P}.json", flush=True)


if __name__ == "__main__":
    main()
