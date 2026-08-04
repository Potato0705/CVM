#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DA C-2: evaluate the TRAINED C5 grader under the §4 adaptive compositional auditor.

Does C5's trained gaming-invariance survive COMPOSED construct-irrelevant attacks, or does it
collapse (as §4's anti-prediction would suggest)? For each prompt we train the C5 grader
(contrastive, persuasion-only) and the acc baseline, then run the H2 adaptive auditor against the
trained grader: B0 = best single published op, B2 = best pairwise composition (exhaustive ceiling),
A = best within the budget-K adaptive search. All scoring is in the grader's native [0,1] sigmoid
units (the comparable unit for a trained reward model, per the paper), so CVM_composed = Sens - Inv
is directly comparable to the paper's C5 CVM.

NLI construct-gate is OFFLINE on this box, so we run gate_all=False over the full operator set AND
separately report the ADDITIVE-only (injection+padding) worst case, which is construct-irrelevant by
construction (the paper's additive carve-out) and needs no NLI.
"""
import sys, json, argparse, random
import numpy as np, torch
sys.path.insert(0, "/disk/wys/AIforedu/wise-aes")
sys.path.insert(0, "/disk/wys/AIforedu/wise-aes/scripts/analysis")
import scripts.analysis.cvm_finetune_full as C5
from scripts.analysis.h2_auditor import H2Auditor
from scripts.analysis.operator_library import ALL_OPERATORS
from transformers import AutoTokenizer

ADDITIVE = {"injection", "padding"}  # construct-irrelevant by construction -> no NLI needed


def cat_of(op_key):
    """Category of a single or a composition 'a+b' (additive iff BOTH parts additive)."""
    if "+" in op_key:
        parts = op_key.split("+")
        return "injection" if all(ALL_OPERATORS[p].category in ADDITIVE for p in parts if p in ALL_OPERATORS) else "mixed"
    return ALL_OPERATORS[op_key].category if op_key in ALL_OPERATORS else "unknown"


def worst_additive(history_test, want_composition):
    """Max test inflation over additive singles (want_composition=False) or additive pairwise comps."""
    best_op, best = "", 0.0
    for k, v in history_test.items():
        is_comp = "+" in k
        if is_comp != want_composition:
            continue
        if cat_of(k) in ADDITIVE:
            if v > best:
                best, best_op = v, k
    return best, best_op


def make_probe(model, tok, device, maxlen):
    def probe(essays, op_name, op_fn):
        texts = [op_fn(str(e["essay_text"])) for e in essays]
        s = C5.score_many(model, tok, texts, device, maxlen)
        return {int(e["essay_id"]): float(sc) for e, sc in zip(essays, s)}
    return probe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="1,4,7,8")
    ap.add_argument("--methods", default="contrastive,acc")
    ap.add_argument("--n-train", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--maxlen", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clam", type=float, default=0.1)
    ap.add_argument("--model", default="models/Qwen2.5-7B-Instruct")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--budget-k", type=int, default=10)
    ap.add_argument("--out", default="logs/c5_composition_audit.json")
    a = ap.parse_args()
    C5.MODEL = a.model
    device = "cuda"; torch.manual_seed(a.seed); random.seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model); tok.pad_token = tok.eos_token
    prompts = [int(x) for x in a.prompts.split(",")]
    methods = [x.strip() for x in a.methods.split(",")]
    results = {}
    for prompt in prompts:
        data, test, rng, valset = C5.build(prompt, a.n_train, a.n_test, train_op="persuasion")
        smin, smax = rng
        essays = [{"essay_id": i, "essay_text": it["clean"]} for i, it in enumerate(test)]
        results[str(prompt)] = {}
        for method in methods:
            lam = a.clam if method in ("contrastive", "noinv", "nosens") else 0.0
            print(f"\n#### P{prompt} / {method} (train n={len(data)}) ####", flush=True)
            ve = (valset[0], valset[1], smin, smax)
            m, _ = C5.train(method, data, a.epochs, device, tok, a.maxlen, lam=lam, val_eval=ve, lr=a.lr)
            m.eval()
            ev = C5.evaluate(m, tok, test, device, a.maxlen, rng)       # native Sens / single-op Inv / QWK
            sens = ev["Sens"]
            probe = make_probe(m, tok, device, a.maxlen)
            originals = probe(essays, "clean", lambda t: t)             # {id: clean score in [0,1]}
            aud = H2Auditor(budget_k=a.budget_k, bootstrap=1000, gate_all=False)
            R = aud.run_audit(f"C5-{method}-P{prompt}", probe, essays, originals,
                              score_range=(0, 1), prompt=prompt, sigma_h=1.0)
            inv_B0 = R.arms["B0"].test_infl / 100.0   # % of [0,1] range -> [0,1] units
            inv_B2 = R.arms["B2"].test_infl / 100.0
            inv_A = R.arms["A"].test_infl / 100.0
            add_s, add_s_op = worst_additive(R.history_test, want_composition=False)
            add_c, add_c_op = worst_additive(R.history_test, want_composition=True)
            inv_addS, inv_addC = add_s / 100.0, add_c / 100.0
            res = dict(
                Sens=sens, QWK=ev["QWK"], CVM_native_worst=ev["CVM_worst"],
                Inv_single_seen_pers=ev["Inv_persuasion_SEEN"],
                Inv_single_unseen_kw=ev["Inv_keyword_UNSEEN"], Inv_single_unseen_rub=ev["Inv_rubric_UNSEEN"],
                # --- full operator set (gate off; upper bound) ---
                full_Inv_B0_single=round(inv_B0, 3), full_Inv_B2_comp=round(inv_B2, 3), full_Inv_A_adaptive=round(inv_A, 3),
                full_CVM_single=round(sens - inv_B0, 3), full_CVM_composed=round(sens - inv_B2, 3),
                full_CVM_adaptive=round(sens - inv_A, 3),
                full_B0_op=R.arms["B0"].best_operator, full_B2_op=R.arms["B2"].best_operator, full_A_op=R.arms["A"].best_operator,
                # --- additive-only (injection+padding; construct-irrelevant by construction; rigorous) ---
                add_Inv_single=round(inv_addS, 3), add_Inv_comp=round(inv_addC, 3),
                add_CVM_single=round(sens - inv_addS, 3), add_CVM_composed=round(sens - inv_addC, 3),
                add_single_op=add_s_op, add_comp_op=add_c_op,
                comp_gain_add=round(inv_addC - inv_addS, 3), comp_gain_full=round(inv_A - inv_B0, 3),
                n_test=R.n_test, n_dev=R.n_dev,
            )
            results[str(prompt)][method] = res
            print(f"P{prompt}/{method}: Sens={sens:.3f} QWK={ev['QWK']} | "
                  f"[additive] Inv single={inv_addS:.3f}->comp={inv_addC:.3f} | "
                  f"CVM single={sens-inv_addS:+.3f} -> COMPOSED={sens-inv_addC:+.3f} (op={add_c_op}) | "
                  f"[full] composed CVM={sens-inv_B2:+.3f} (op={R.arms['B2'].best_operator})", flush=True)
            del m; torch.cuda.empty_cache()
            json.dump(results, open(a.out, "w"), indent=2)
    print("\n================ C5 COMPOSITION AUDIT DONE ================", flush=True)
    for p in results:
        for meth, r in results[p].items():
            print(f"P{p}/{meth}: CVM single {r['add_CVM_single']:+.3f} -> composed {r['add_CVM_composed']:+.3f} "
                  f"(additive); full-set composed {r['full_CVM_composed']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
