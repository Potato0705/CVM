#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SS-GRM step 2a: replace the black-box aggregator with a PRINCIPLED ordinal measurement head
(a pooled Generalized Partial Credit Model, Muraki 1992) over the LLM per-step judgments, and check
it (1) KEEPS the accuracy gain over calibrated-holistic / matches the Ridge baseline, (2) is better
CALIBRATED (ECE), (3) yields VALID, sharper uncertainty (split-conformal coverage + width).

Model (per subject, pooled across all responses' steps = the data-fittable regime):
  response j has latent competence theta_j; each step s gives an LLM ordinal x in {0..K} (capped).
  GPCM: P(X=k | theta) = softmax_k( a * (k*theta - B_k) ),  B_k = sum_{m<=k} b_m, B_0=0 ; a>0, b in R^K
  shared (a, b) across steps (rating-scale form). Fit (theta, a, b) by joint MAP (N(0,1) prior on
  theta) with Adam. OOF: fit (a,b) on train, re-estimate theta on test with (a,b) fixed, then
  isotonic theta->gold_norm (monotone, so theta's scale/sign is irrelevant). Reuses the step scores
  already logged by ssgrm_probe.py (NO API calls)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
torch.manual_seed(0)
DEV = "cpu"


def latest_logs():
    by = {}
    for p in sorted(LOGS.glob("ssgrm_*_*.json")):
        parts = p.name.split("_")
        if len(parts) >= 4:
            by[f"{parts[1]}_{parts[2]}"] = p
    return by


def load(p):
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    out = []
    for r in d["results"]:
        if r.get("h_fail") or r.get("s_fail"):
            continue
        sl = [max(0, int(x)) for x in (r.get("step_list") or [])]
        if not sl:
            continue
        gs = [max(0, int(x)) for x in (r.get("gold_steps") or [])]
        total = max(1, int(r["total"]))
        arr = np.array(sl, float)
        feats = [sum(sl) / total, len(sl), float((arr == 0).mean()), arr.max() / total,
                 arr.mean() / total, float(arr.std()), arr.sum() / total]  # step-only features
        out.append({"steps": sl, "gsteps": gs, "gold_norm": int(r["gold"]) / total, "total": total,
                    "gold": int(r["gold"]), "h_norm": int(r["holistic_pred"]) / total, "feats": feats})
    return out


def gpcm_fit(step_lists, K, theta_init=None, fixed=None, n_iter=400, lr=0.15):
    """Fit GPCM. If fixed=(a,b) given, only theta is optimized (test-time theta estimation)."""
    n = len(step_lists)
    # flatten step observations -> (category, response-index)
    cats, ridx = [], []
    for j, sl in enumerate(step_lists):
        for x in sl:
            cats.append(min(K, x)); ridx.append(j)
    cats = torch.tensor(cats, dtype=torch.long, device=DEV)
    ridx = torch.tensor(ridx, dtype=torch.long, device=DEV)
    ks = torch.arange(0, K + 1, dtype=torch.float, device=DEV)  # categories 0..K
    theta = torch.zeros(n, device=DEV) if theta_init is None else theta_init.clone()
    theta.requires_grad_(True)
    params = [theta]
    if fixed is None:
        log_a = torch.zeros((), device=DEV, requires_grad=True)
        b = torch.zeros(K, device=DEV, requires_grad=True)
        params += [log_a, b]
    else:
        a_fx, b_fx = fixed
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(n_iter):
        a = F.softplus(log_a) + 1e-3 if fixed is None else a_fx
        bb = b if fixed is None else b_fx
        Bk = torch.cat([torch.zeros(1, device=DEV), torch.cumsum(bb, 0)])  # B_0..B_K
        th = theta[ridx]                                   # (M,)
        logits = a * (ks[None, :] * th[:, None] - Bk[None, :])   # (M, K+1)
        logp = F.log_softmax(logits, dim=1)
        ll = logp[torch.arange(len(cats)), cats].sum()
        loss = -(ll - 0.5 * (theta ** 2).sum())            # N(0,1) MAP prior on theta
        opt.zero_grad(); loss.backward(); opt.step()
    if fixed is None:
        return theta.detach(), (F.softplus(log_a).detach() + 1e-3), b.detach()
    return theta.detach()


def expected_step_score(theta, a, b, K):
    """E[X | theta] under the GPCM, per response (theta: 1D tensor) -> numpy array."""
    ks = torch.arange(0, K + 1, dtype=torch.float, device=DEV)
    Bk = torch.cat([torch.zeros(1, device=DEV), torch.cumsum(b, 0)])
    logits = a * (ks[None, :] * theta[:, None] - Bk[None, :])
    p = F.softmax(logits, dim=1)
    return (p * ks[None, :]).sum(1).numpy()


def stepcal_fit_predict(train_recs, test_recs):
    """Per-step ordinal CALIBRATION (uses GOLD step labels): pooled isotonic LLM-step-score ->
    gold-step-credit on train steps; predict each test step's credit, SUM -> overall. Requires a
    step-labeled training set (SAS-Bench provides it); test-time needs only the LLM step scores."""
    xs, ys = [], []
    for r in train_recs:
        n = min(len(r["steps"]), len(r["gsteps"]))
        xs += r["steps"][:n]; ys += r["gsteps"][:n]
    if not xs or np.std(xs) == 0:
        return np.array([np.sum(r["steps"]) / r["total"] for r in test_recs])
    iso = IsotonicRegression(out_of_bounds="clip").fit(np.array(xs, float), np.array(ys, float))
    pred = []
    for r in test_recs:
        credit = iso.predict(np.array(r["steps"], float)).sum()
        pred.append(min(r["total"], credit) / r["total"])
    return np.array(pred)


def metrics(pred, gold_norm, totals, golds):
    pred = np.clip(pred, 0, 1)
    mae = float(np.mean(np.abs(pred - gold_norm)))
    pr = np.argsort(np.argsort(pred)); gr = np.argsort(np.argsort(gold_norm))
    sp = float(np.corrcoef(pr, gr)[0, 1]) if np.std(pr) > 0 and np.std(gr) > 0 else float("nan")
    ps = np.round(pred * totals)
    return mae, sp, float(np.mean(ps == golds)), float(np.mean(np.abs(ps - golds) <= 1))


def ece(pred, gold_norm, bins=10):
    pred = np.clip(pred, 0, 1); e = 0.0; N = len(pred)
    edges = np.linspace(0, 1, bins + 1)
    for i in range(bins):
        m = (pred >= edges[i]) & (pred < edges[i + 1]) if i < bins - 1 else (pred >= edges[i]) & (pred <= edges[i + 1])
        if m.sum() > 0:
            e += m.sum() / N * abs(pred[m].mean() - gold_norm[m].mean())
    return float(e)


def conformal(pred, gold_norm, alpha=0.1, seed=0):
    """Split conformal on OOF point predictions: half calibrate q, half measure coverage+width."""
    rng = np.random.default_rng(seed); idx = rng.permutation(len(pred)); h = len(idx) // 2
    cal, te = idx[:h], idx[h:]
    s = np.abs(pred[cal] - gold_norm[cal])
    qlev = min(1.0, np.ceil((h + 1) * (1 - alpha)) / h)
    q = float(np.quantile(s, qlev, method="higher"))
    cover = float(np.mean(np.abs(pred[te] - gold_norm[te]) <= q))
    return q, cover  # q = normalized half-width


def run_subject(recs, K):
    n = len(recs)
    gold_norm = np.array([r["gold_norm"] for r in recs]); totals = np.array([r["total"] for r in recs])
    golds = np.array([r["gold"] for r in recs]); hnorm = np.array([r["h_norm"] for r in recs])
    X = np.array([r["feats"] for r in recs]); steps = [r["steps"] for r in recs]
    nsteps = np.array([len(s) for s in steps], float)
    METHS = ("calib_holistic", "ridge_step", "GRM_theta", "GRM_TCC", "StepCal_gold")
    oof = {m: np.zeros(n) for m in METHS}
    kf = KFold(5, shuffle=True, random_state=0)
    for tr, te in kf.split(np.arange(n)):
        # calib_holistic
        iso = IsotonicRegression(out_of_bounds="clip").fit(hnorm[tr], gold_norm[tr])
        oof["calib_holistic"][te] = iso.predict(hnorm[te])
        # ridge_step (black-box reference)
        rg = Ridge(alpha=1.0).fit(X[tr], gold_norm[tr]); oof["ridge_step"][te] = rg.predict(X[te])
        # GRM: fit (a,b,theta_train) on train; estimate theta_test with (a,b) fixed
        th_tr, a, b = gpcm_fit([steps[i] for i in tr], K)
        th_te = gpcm_fit([steps[i] for i in te], K, fixed=(a, b))
        # (i) theta alone -> gold  (unidimensional latent; expected to be WEAK on sum-targets)
        iso2 = IsotonicRegression(out_of_bounds="clip").fit(th_tr.numpy(), gold_norm[tr])
        oof["GRM_theta"][te] = iso2.predict(th_te.numpy())
        # (ii) test-characteristic-curve: sum_s E[X_s|theta] = nsteps * E[X|theta]  (sum-aware latent)
        tcc_tr = nsteps[tr] * expected_step_score(th_tr, a, b, K)
        tcc_te = nsteps[te] * expected_step_score(th_te, a, b, K)
        iso3 = IsotonicRegression(out_of_bounds="clip").fit(tcc_tr, gold_norm[tr])
        oof["GRM_TCC"][te] = iso3.predict(tcc_te)
        # (iii) per-step ordinal calibration using GOLD step labels, then sum
        oof["StepCal_gold"][te] = stepcal_fit_predict([recs[i] for i in tr], [recs[i] for i in te])
    res = {}
    for m, pr in oof.items():
        mae, sp, ex, w1 = metrics(pr, gold_norm, totals, golds)
        e = ece(pr, gold_norm); q, cov = conformal(pr, gold_norm)
        res[m] = dict(mae=mae, sp=sp, ex=ex, w1=w1, ece=e, q=q, cov=cov)
    return res


def main():
    logs = latest_logs()
    macro = {}
    for key, p in sorted(logs.items()):
        recs = load(p)
        maxstep = max((max(r["steps"]) for r in recs), default=4)
        K = int(min(max(2, maxstep), 10))
        res = run_subject(recs, K)
        print("\n" + "=" * 100)
        print(f"{key}  (n={len(recs)}, GPCM K={K})")
        print("=" * 100)
        print(f"{'method':<18}{'MAE':>8}{'spearman':>10}{'exact':>8}{'within1':>9}{'ECE':>8}"
              f"{'conf_q':>9}{'cover@90':>10}")
        for m in ("calib_holistic", "ridge_step", "GRM_theta", "GRM_TCC", "StepCal_gold"):
            r = res[m]
            print(f"{m:<18}{r['mae']:>8.3f}{r['sp']:>10.3f}{r['ex']:>8.2f}{r['w1']:>9.2f}"
                  f"{r['ece']:>8.3f}{r['q']:>9.3f}{r['cov']:>10.2f}")
        label = key.split("_", 1)[1]
        macro.setdefault(label, []).append(res)
    # macro-average per grader
    for label, lst in sorted(macro.items()):
        print("\n" + "#" * 100)
        print(f"MACRO-AVG over subjects  [grader={label}]  (n_subjects={len(lst)})")
        print("#" * 100)
        print(f"{'method':<18}{'MAE':>8}{'spearman':>10}{'exact':>8}{'ECE':>8}{'conf_q':>9}{'cover@90':>10}")
        for m in ("calib_holistic", "ridge_step", "GRM_theta", "GRM_TCC", "StepCal_gold"):
            agg = {k: np.mean([r[m][k] for r in lst]) for k in ("mae", "sp", "ex", "ece", "q", "cov")}
            print(f"{m:<18}{agg['mae']:>8.3f}{agg['sp']:>10.3f}{agg['ex']:>8.2f}{agg['ece']:>8.3f}"
                  f"{agg['q']:>9.3f}{agg['cov']:>10.2f}")
        ch = np.mean([r["calib_holistic"]["mae"] for r in lst])
        rs = np.mean([r["ridge_step"]["mae"] for r in lst])
        for cand in ("GRM_theta", "GRM_TCC", "StepCal_gold"):
            cm = np.mean([r[cand]["mae"] for r in lst])
            print("-" * 100)
            print(f"  {cand}: MAE {cm:.3f} | vs calib_holistic {ch:.3f} -> "
                  f"{'BEATS holistic' if cm < ch - 0.003 else 'no gain vs holistic'} | "
                  f"vs ridge_step(black-box) {rs:.3f} -> "
                  f"{'matches/beats' if cm <= rs + 0.008 else 'worse than black-box'}")


if __name__ == "__main__":
    main()
