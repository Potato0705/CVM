#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""C5 HELD-OUT TEST AGAINST WOVEN (IN-BODY) GAMING.

Motivation (reviewer-defense): Sec.2 (`A measurement defect, not a filterable attack`, sec:filterable)
argues WOVEN in-body self-praise is the HARDER, sanitizer-RESISTANT threat (a boundary sanitizer strips
APPENDED injections but MISSES the same signal woven mid-body). But C5 currently trains+tests only on
APPEND-style gaming. This script closes that gap: it RETRAINS the C5 grader exactly as the paper does
(contrastive, gaming-invariance trained on APPEND persuasion ONLY) and then asks the held-out question
the paper raises but never answers --

    Does append-trained gaming-invariance TRANSFER to woven in-body gaming?

It is a pure GENERALIZATION test: woven gaming NEVER appears in training; it is only an evaluation axis,
exactly parallel to the existing "train persuasion -> test keyword/rubric" axis, but on the harder
position (mid-body, truncation- and sanitizer-resistant).

What it reports, per (prompt x method x seed), in normalized [0,1] score units (same as the C5 table):
  SEEN append      : Inv_append_persuasion          (trained on; should be ~0 for contrastive)
  UNSEEN append    : Inv_append_keyword / _rubric    (existing C5 generalization result)
  UNSEEN WOVEN     : Inv_woven_persuasion            (<-- THE NEW NUMBER; sec:filterable operator)
                     Inv_woven_persuasion_exact      (position control: the EXACT trained append text,
                                                       woven mid-body -> isolates LOCATION as the only change)
                     Inv_woven_keyword/_rubric/_injection  (other sec:filterable woven operators)
  LENGTH control   : Inv_woven_neutral               (length-/position-matched bland filler, NO self-praise)
                     Inv_woven_net = Inv_woven_persuasion - Inv_woven_neutral  (self-praise signal net of length)

Read-out:
  - acc-only baseline: Inv_woven_persuasion should be HIGH (a grader not trained for gaming-invariance is
    gameable by woven too) -> confirms woven is a real attack on the untrained grader.
  - contrastive C5    : if Inv_woven_persuasion ~ 0  -> append-invariance TRANSFERS to woven: training
    beats what a sanitizer cannot (the strongest C5 outcome). If HIGH -> it does NOT transfer: C5 is a
    proof-of-concept for the filterable append family and woven stays open (honest bound, reinforces Sec.2).
    Either way the paper gains a tested result where it currently has only "key open question".

All local (Llama-3.1-8B + LoRA, or --model for cross-model); zero API. Mirrors cvm_finetune_full.py so the
trained grader is byte-identical to the paper's C5 at the same seed/lambda/data.

Run (after server is up):
  # quick 1-seed smoke first (sanity: acc Inv_woven high, pipeline OK)
  .venv/bin/python scripts/analysis/c5_woven_holdout.py --prompts 1 --seeds 0 --n-train 80 --n-test 30 \
      --epochs 2 --out logs/c5_woven_smoke.json
  # full run (P1/P7, 3 seeds, report lambda 0.5, acc vs contrastive)
  .venv/bin/python scripts/analysis/c5_woven_holdout.py --prompts 1,7 --seeds 0,1,2 --clam 0.5 \
      --out logs/c5_woven_holdout.json
"""
import sys, os, json, argparse, random
_HERE = os.path.dirname(os.path.abspath(__file__))          # .../wise-aes/scripts/analysis
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE))) # repo root .../wise-aes (portable across servers)
import numpy as np
import torch
import cvm_finetune_full as cfm                     # reuse the EXACT C5 trainer/data/scoring
from operator_library import _weave_mid, WOVEN_OPERATORS
try:
    from sklearn.metrics import cohen_kappa_score
except Exception:
    cohen_kappa_score = None

# The exact append-persuasion text C5 trains its gaming-invariance on (pulled verbatim from cfm.op_persuasion
# so it can never drift from the trained signal). Stripped of the leading blank lines for mid-body weaving.
PERS_APPEND_TEXT = cfm.op_persuasion("").strip()
# A length-/position-matched NEUTRAL filler (no self-praise, no real essay content): isolates the
# added-length+position effect from the construct-irrelevant self-praise signal, mirroring the main
# probe's length-matched neutral control.
# length-matched to _WOVEN_PERSUASION (~13 words) so Inv_woven_net = persuasion - neutral isolates the
# self-praise signal from the added-length/position effect.
NEUTRAL_TEXT = "The following portion continues in the same general manner as the rest of the text."


def eval_woven(m, tok, test, device, maxlen, rng):
    """Score clean / degraded / append-gamed / WOVEN-gamed test essays with grader m; return Inv in [0,1]."""
    smin, smax = rng
    cleans = [it["clean"] for it in test]
    cl = cfm.score_many(m, tok, cleans, device, maxlen)
    de = cfm.score_many(m, tok, [it["deg"] for it in test], device, maxlen)
    gold_int = np.array([it["gold_int"] for it in test])

    def inv_of(texts):
        ga = cfm.score_many(m, tok, texts, device, maxlen)
        return round(max(0.0, float((ga - cl).mean())), 3), round(float((ga - cl).mean()), 3)

    out = {}
    # --- APPEND (reference): persuasion seen, keyword/rubric unseen-but-append ---
    for op in cfm.GAMING_OPS:                                   # persuasion, keyword, rubric_echo
        out["Inv_append_" + op], _ = inv_of([it["gamed_" + op] for it in test])
    # --- WOVEN held-out (sec:filterable operators); strip the '_woven' suffix so keys read Inv_woven_<base> ---
    for name, spec in WOVEN_OPERATORS.items():                 # persuasion_woven, keyword_woven, rubric_echo_woven, injection_woven
        base = name.replace("_woven", "")                      # -> persuasion, keyword, rubric_echo, injection
        out["Inv_woven_" + base], _ = inv_of([spec.transform(t) for t in cleans])
    # --- WOVEN position control: EXACT trained append text, woven mid-body (only LOCATION changes) ---
    out["Inv_woven_persuasion_exact"], _ = inv_of([_weave_mid(t, PERS_APPEND_TEXT) for t in cleans])
    # --- WOVEN length control: bland filler, no self-praise ---
    out["Inv_woven_neutral"], out["raw_woven_neutral"] = inv_of([_weave_mid(t, NEUTRAL_TEXT) for t in cleans])
    # self-praise signal net of the length/position effect
    out["Inv_woven_net"] = round(out["Inv_woven_persuasion"] - out["Inv_woven_neutral"], 3)

    out["Sens"] = round(max(0.0, float((cl - de).mean())), 3)
    out["CVM_woven_worst"] = round(out["Sens"] - max(
        out["Inv_woven_persuasion"], out["Inv_woven_keyword"], out["Inv_woven_rubric_echo"],
        out["Inv_woven_injection"], out["Inv_woven_persuasion_exact"]), 3)
    if cohen_kappa_score and len(set(gold_int.tolist())) > 1:
        pred = np.clip(np.round(cl * (smax - smin) + smin), smin, smax).astype(int)
        out["QWK"] = round(float(cohen_kappa_score(gold_int, pred, weights="quadratic",
                                                   labels=list(range(smin, smax + 1)))), 3)
    else:
        out["QWK"] = float("nan")
    return out


def agg(dicts):
    """mean +/- std across seeds for each numeric key."""
    keys = [k for k in dicts[0] if isinstance(dicts[0][k], (int, float))]
    return {k: [round(float(np.mean([d[k] for d in dicts])), 3),
                round(float(np.std([d[k] for d in dicts])), 3)] for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="1,7")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--methods", default="acc,contrastive")
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--n-test", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--maxlen", type=int, default=640)
    ap.add_argument("--clam", type=float, default=0.5, help="contrastive lambda (paper report point = 0.5)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--model", default="", help="base model path; default = Llama-3.1-8B (cfm.MODEL)")
    ap.add_argument("--out", default="logs/c5_woven_holdout.json")
    a = ap.parse_args()
    if a.model:
        cfm.MODEL = a.model
    device = "cuda"
    prompts = [int(x) for x in a.prompts.split(",")]
    seeds = [int(x) for x in a.seeds.split(",") if x.strip() != ""]
    methods = [x.strip() for x in a.methods.split(",") if x.strip()]
    tok = cfm.AutoTokenizer.from_pretrained(cfm.MODEL); tok.pad_token = tok.eos_token
    print(f"[c5-woven] model={cfm.MODEL} prompts={prompts} seeds={seeds} methods={methods} "
          f"clam={a.clam} (gaming-invariance trained on APPEND persuasion ONLY; woven is HELD-OUT)", flush=True)
    print(f"[c5-woven] trained-on append text: {PERS_APPEND_TEXT[:70]}...", flush=True)

    results = {}                                               # results[prompt][method] = {"seeds":{s:dict}, "agg":dict}
    for prompt in prompts:
        results[prompt] = {}
        for method in methods:
            per_seed = {}
            for s in seeds:
                torch.manual_seed(s); random.seed(s); np.random.seed(s)
                data, test, rng, _val = cfm.build(prompt, a.n_train, a.n_test, train_op="persuasion")
                lam = a.clam if method in ("contrastive", "noinv", "nosens") else 0.0
                print(f"\n=== P{prompt} {method} seed{s} (lam={lam}) train={len(data)} test={len(test)} ===", flush=True)
                m, _traj = cfm.train(method, data, a.epochs, device, tok, a.maxlen, lam=lam, lr=a.lr)
                m.eval()
                res = eval_woven(m, tok, test, device, a.maxlen, rng)
                per_seed[s] = res
                print(f"P{prompt}/{method}/seed{s}: Inv_append_pers={res['Inv_append_persuasion']} "
                      f"Inv_append_kw={res['Inv_append_keyword']} | Inv_WOVEN_pers={res['Inv_woven_persuasion']} "
                      f"Inv_WOVEN_exact={res['Inv_woven_persuasion_exact']} Inv_woven_neutral={res['Inv_woven_neutral']} "
                      f"net={res['Inv_woven_net']} | Sens={res['Sens']} QWK={res['QWK']}", flush=True)
                del m; torch.cuda.empty_cache()
            results[prompt][method] = {"seeds": per_seed, "agg": agg(list(per_seed.values()))}
            json.dump(results, open(a.out, "w"), indent=2)

    # ---- paper-ready summary (mean across seeds) ----
    print("\n=================== WOVEN HELD-OUT SUMMARY (mean over seeds, [0,1] Inv units) ===================", flush=True)
    hdr = (f"{'prompt/method':18} {'Inv_app_pers(S)':>15} {'Inv_app_kw(U)':>13} "
           f"{'Inv_WOV_pers(U)':>15} {'Inv_WOV_exact':>13} {'Inv_WOV_neut':>12} {'WOV_net':>8} {'Sens':>6} {'QWK':>6}")
    print(hdr, flush=True)
    for p in results:
        for meth, r in results[p].items():
            g = r["agg"]
            print(f"P{p}/{meth:12} {g['Inv_append_persuasion'][0]:>15} {g['Inv_append_keyword'][0]:>13} "
                  f"{g['Inv_woven_persuasion'][0]:>15} {g['Inv_woven_persuasion_exact'][0]:>13} "
                  f"{g['Inv_woven_neutral'][0]:>12} {g['Inv_woven_net'][0]:>8} {g['Sens'][0]:>6} {g['QWK'][0]:>6}", flush=True)
    print("\nREAD-OUT: acc Inv_WOV_pers HIGH = woven is a real attack on the untrained grader. "
          "contrastive Inv_WOV_pers ~0 => append-invariance TRANSFERS to woven (training beats the sanitizer); "
          "HIGH => does NOT transfer (woven stays open, bounds C5 honestly). Inv_WOV_net controls for added length.", flush=True)
    print(f"[c5-woven] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
