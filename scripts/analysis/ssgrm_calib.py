#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SS-GRM decisive test: does a learned measurement model over LLM step-scores beat (or add
value on top of) holistic scoring? Reuses step-scores already logged by ssgrm_probe.py (NO new
API calls). Compares, via 5-fold OOF in normalized [0,1] score space:
  raw_holistic, raw_step_sum, calib_holistic (isotonic), calib_step (isotonic),
  ridge_step (step features), ridge_all (holistic+step), gbm_all (holistic+step).
Key contrasts: calib_step vs calib_holistic; ridge/gbm_all vs calib_holistic (does the step
structure add INCREMENTAL value over a well-calibrated holistic grader?)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
try:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import KFold
    HAVE_SK = True
except Exception as e:  # pragma: no cover
    HAVE_SK = False
    print(f"[warn] sklearn missing ({e}); only raw metrics will be shown")


def latest_logs():
    """key = subject_label (e.g. 'math_dschat'); latest timestamp wins per (subject,grader)."""
    by = {}
    for p in sorted(LOGS.glob("ssgrm_*_*.json")):
        parts = p.name.split("_")
        if len(parts) < 4:
            continue
        key = f"{parts[1]}_{parts[2]}"
        by[key] = p
    return by


def load(p):
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    recs = []
    for r in d["results"]:
        if r.get("h_fail") or r.get("s_fail"):
            continue
        sl = r.get("step_list") or []
        total = max(1, int(r["total"]))
        gold = int(r["gold"]); h = int(r["holistic_pred"]); s = int(r["step_pred"])
        arr = np.array(sl, float) if sl else np.array([0.0])
        feats = [
            s / total,                      # 0: step-sum (capped) normalized
            h / total,                      # 1: holistic normalized
            float(len(sl)),                 # 2: n_steps
            float((arr == 0).mean()),       # 3: frac zero steps
            arr.max() / total,              # 4: max step / total
            arr.mean() / total,             # 5: mean step / total
            float(arr.std()),               # 6: std of raw step scores
            arr.sum() / total,              # 7: raw (pre-cap) sum / total
        ]
        recs.append({"gold": gold, "total": total, "gold_norm": gold / total,
                     "h_norm": h / total, "s_norm": s / total, "feats": feats})
    return recs


def spearman(a, b):
    ar = np.argsort(np.argsort(a)); br = np.argsort(np.argsort(b))
    return float(np.corrcoef(ar, br)[0, 1]) if np.std(ar) > 0 and np.std(br) > 0 else float("nan")


def ev(pred_norm, recs):
    pred_norm = np.clip(np.asarray(pred_norm, float), 0, 1)
    gold_norm = np.array([r["gold_norm"] for r in recs])
    totals = np.array([r["total"] for r in recs]); golds = np.array([r["gold"] for r in recs])
    mae = float(np.mean(np.abs(pred_norm - gold_norm)))
    sp = spearman(pred_norm, gold_norm)
    ps = np.round(pred_norm * totals)
    return mae, sp, float(np.mean(ps == golds)), float(np.mean(np.abs(ps - golds) <= 1))


def oof(recs, kind, cols=None):
    X = np.array([r["feats"] for r in recs]); y = np.array([r["gold_norm"] for r in recs])
    pred = np.zeros(len(recs))
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in kf.split(X):
        if kind == "iso":
            m = IsotonicRegression(out_of_bounds="clip")
            m.fit(X[tr, cols[0]], y[tr]); pred[te] = m.predict(X[te, cols[0]])
        elif kind == "ridge":
            m = Ridge(alpha=1.0); m.fit(X[tr][:, cols], y[tr]); pred[te] = m.predict(X[te][:, cols])
        elif kind == "gbm":
            m = GradientBoostingRegressor(n_estimators=120, max_depth=2, learning_rate=0.05,
                                          subsample=0.8, random_state=0)
            m.fit(X[tr][:, cols], y[tr]); pred[te] = m.predict(X[te][:, cols])
    return pred


STEP_COLS = [0, 2, 3, 4, 5, 6, 7]   # step-derived features (exclude holistic at idx 1)
ALL_COLS = [0, 1, 2, 3, 4, 5, 6, 7]
# ablation: drop n_steps (idx2) — the only ORACLE-segmentation feature (human step count).
# If gains survive without it, they come from LLM per-step judgments, not annotation leakage.
ALL_NOSEG = [0, 1, 3, 4, 5, 6, 7]
STEP_NOSEG = [0, 3, 4, 5, 6, 7]


def report(name, recs):
    n = len(recs)
    print("\n" + "=" * 92)
    print(f"{name}  (n={n})")
    print("=" * 92)
    gn = np.array([r["gold_norm"] for r in recs])
    print(f"  gold_norm dist: frac@0={np.mean(gn <= 1e-9):.2f} frac@1={np.mean(gn >= 1 - 1e-9):.2f} "
          f"mid={np.mean((gn > 1e-9) & (gn < 1 - 1e-9)):.2f} mean={gn.mean():.2f}  (bimodal => big gains can be 'easy')")
    print(f"{'method':<22}{'MAE_norm':>10}{'spearman':>10}{'exact':>8}{'within1':>9}")
    rows = [("raw_holistic", np.array([r["h_norm"] for r in recs])),
            ("raw_step_sum", np.array([r["s_norm"] for r in recs]))]
    if HAVE_SK:
        rows += [
            ("calib_holistic(iso)", oof(recs, "iso", [1])),
            ("calib_step(iso)", oof(recs, "iso", [0])),
            ("ridge_step", oof(recs, "ridge", STEP_COLS)),
            ("ridge_all(h+step)", oof(recs, "ridge", ALL_COLS)),
            ("gbm_all(h+step)", oof(recs, "gbm", ALL_COLS)),
            ("ridge_all_noNsteps", oof(recs, "ridge", ALL_NOSEG)),
            ("gbm_all_noNsteps", oof(recs, "gbm", ALL_NOSEG)),
            ("ridge_step_noNsteps", oof(recs, "ridge", STEP_NOSEG)),
        ]
    res = {}
    for nm, pr in rows:
        mae, sp, ex, w1 = ev(pr, recs)
        res[nm] = (mae, sp, ex, w1)
        print(f"{nm:<22}{mae:>10.3f}{sp:>10.3f}{ex:>8.2f}{w1:>9.2f}")
    if HAVE_SK:
        # permutation control: shuffle gold vs features; an honest OOF pipeline MUST give spearman~0.
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(recs))
        shuf = [{**recs[i], "gold_norm": recs[perm[i]]["gold_norm"]} for i in range(len(recs))]
        pr = oof(shuf, "gbm", ALL_COLS)
        smae, ssp, _, _ = ev(pr, shuf)
        print(f"{'gbm_all[SHUF-y CTRL]':<22}{smae:>10.3f}{ssp:>10.3f}{'--':>8}{'--':>9}")
        ch = res["calib_holistic(iso)"][0]; best = min((v[0], k) for k, v in res.items())
        addv = res["gbm_all(h+step)"][0]
        print("-" * 92)
        print(f"  calib_holistic MAE={ch:.3f} | best={best[1]}({best[0]:.3f}) | "
              f"gbm_all(h+step) MAE={addv:.3f} -> "
              f"step adds value: {'YES' if addv < ch - 0.003 else 'no'}")
    return res


def main():
    logs = latest_logs()
    print("[calib] using logs:")
    for k, v in sorted(logs.items()):
        print(f"   {k}: {v.name}")
    bylabel = {}
    for key, p in sorted(logs.items()):
        _subj, label = key.split("_", 1)
        recs = load(p)
        report(key, recs)
        bylabel.setdefault(label, []).extend(recs)
    for label, recs in sorted(bylabel.items()):  # per-grader pooled = the cross-grader headline
        report(f"POOLED[{label}] all-subjects", recs)


if __name__ == "__main__":
    main()
