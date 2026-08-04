# -*- coding: utf-8 -*-
"""M4 (reviewer): the 64 grader x prompt cells are NOT independent samples
(each grader recurs across 8 prompts; each prompt across 8 graders). So a plain
binomial CI on the failure proportion understates uncertainty. This script gives
CLUSTER-AWARE inference on the audit-failure proportion:

  * two-way (grader AND prompt) cluster bootstrap  -> 95% CI
  * leave-one-grader-out / leave-one-prompt-out      -> no single cluster drives it
  * naive binomial CI (shown only for contrast: it is too narrow)

Failure := CVM <= 0 (audit-negative).  Headline cells: QWK>=0.5 subset (the
"deployable-accuracy" claim, paper's 18/27) and all 64 (the 57/64 claim).

Run:  .venv/Scripts/python.exe scripts/analysis/m4_cluster_bootstrap.py
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SEED = 20260624
B = 20000
QWK_BAR = 0.5


def load_matrix(path):
    """Return list of cells: (grader, prompt, cvm_primary, qwk, cvm_worst)."""
    d = json.load(open(path, encoding="utf-8"))
    m = d["matrix"]
    cells = []
    for p, row in m.items():
        for g, c in row.items():
            if c is None or c.get("cvm") is None:
                continue
            cw = c.get("cvm_worst")
            cells.append((g, str(p), float(c["cvm"]), float(c.get("qwk", float("nan"))),
                          float(cw) if cw is not None else float(c["cvm"])))
    return cells


def fail_frac(cells, qwk_bar=None, mi=2):
    """Fraction failing the audit (cell[mi]<=0), optionally among QWK>=bar.
    mi=2 -> primary CVM (persuasion); mi=4 -> worst-case CVM (max over gaming ops)."""
    sub = [c for c in cells if (qwk_bar is None or (c[3] == c[3] and c[3] >= qwk_bar))]
    if not sub:
        return float("nan"), 0, 0
    nfail = sum(1 for c in sub if c[mi] < 0)   # audit-fail := Inv>Sens (strict), matching the paper
    return nfail / len(sub), nfail, len(sub)


def cluster_bootstrap(cells, qwk_bar, rng, mi=2, dims=("g", "p"), B=B):
    """Cluster bootstrap. dims=('g',) resamples graders only; ('p',) prompts only;
    ('g','p') is the two-way (both margins) bootstrap. Returns failure fractions."""
    graders = sorted({c[0] for c in cells})
    prompts = sorted({c[1] for c in cells})
    idx = {(g, p): (cv, qw, cw) for (g, p, cv, qw, cw) in cells}
    G, P = len(graders), len(prompts)
    out = []
    for _ in range(B):
        gs = rng.integers(0, G, G) if "g" in dims else range(G)
        ps = rng.integers(0, P, P) if "p" in dims else range(P)
        num = den = 0
        for gi in gs:
            for pi in ps:
                key = (graders[gi], prompts[pi])
                if key not in idx:
                    continue
                cv, qw, cw = idx[key]
                if qwk_bar is not None and not (qw == qw and qw >= qwk_bar):
                    continue
                den += 1
                num += ((cv if mi == 2 else cw) < 0)
        if den:
            out.append(num / den)
    return np.array(out)


def loo(cells, drop_dim, qwk_bar, mi=2):
    """Leave-one-(grader|prompt)-out range of the failure fraction."""
    keys = sorted({c[0] if drop_dim == "grader" else c[1] for c in cells})
    res = {}
    for k in keys:
        kept = [c for c in cells if (c[0] if drop_dim == "grader" else c[1]) != k]
        f, nf, n = fail_frac(kept, qwk_bar, mi)
        res[k] = (f, nf, n)
    return res


def wilson(nf, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = nf / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5
    return ((c - h) / d, (c + h) / d)


def block(cells, qwk_bar, mi, name, rng):
    f, nf, n = fail_frac(cells, qwk_bar, mi)
    if n == 0:
        print(f"\n--- {name}: no cells ---"); return
    bg = cluster_bootstrap(cells, qwk_bar, rng, mi, ("g",))
    bp = cluster_bootstrap(cells, qwk_bar, rng, mi, ("p",))
    bgp = cluster_bootstrap(cells, qwk_bar, rng, mi, ("g", "p"))
    pc = lambda a: f"[{np.percentile(a,2.5)*100:.1f}%, {np.percentile(a,97.5)*100:.1f}%]"
    wlo, whi = wilson(nf, n)
    lg = loo(cells, "grader", qwk_bar, mi); lp = loo(cells, "prompt", qwk_bar, mi)
    lg_f = [v[0] for v in lg.values()]; lp_f = [v[0] for v in lp.values()]
    gmin = min(lg, key=lambda k: lg[k][0]); pmin = min(lp, key=lambda k: lp[k][0])
    print(f"\n--- {name}: {nf}/{n} fail = {f*100:.1f}% ---")
    print(f"  grader-clustered bootstrap 95% CI : {pc(bg)}")
    print(f"  prompt-clustered bootstrap 95% CI : {pc(bp)}")
    print(f"  TWO-WAY  cluster bootstrap 95% CI : {pc(bgp)}   <- most conservative")
    print(f"  naive Wilson binomial 95% CI      : [{wlo*100:.1f}%, {whi*100:.1f}%]   (too narrow; ignores clustering)")
    print(f"  leave-one-grader-out range        : [{min(lg_f)*100:.1f}%, {max(lg_f)*100:.1f}%]  (min when dropping '{gmin}')")
    print(f"  leave-one-prompt-out range        : [{min(lp_f)*100:.1f}%, {max(lp_f)*100:.1f}%]  (min when dropping prompt {pmin})")


def analyze(path, label):
    cells = load_matrix(path)
    rng = np.random.default_rng(SEED)
    print(f"\n{'='*72}\n{label}  ({path})\n{'='*72}")
    graders = sorted({c[0] for c in cells}); prompts = sorted({c[1] for c in cells})
    print(f"cells={len(cells)}  graders={len(graders)}  prompts={len(prompts)}")
    # primary CVM (persuasion) is the load-bearing 18/27 claim; worst-case CVM is the 57/64 claim
    block(cells, QWK_BAR, 2, f"QWK>={QWK_BAR}, primary CVM (paper's 18/27)", rng)
    block(cells, None, 4, "all cells, worst-case CVM (paper's 57/64)", rng)


if __name__ == "__main__":
    analyze(os.path.join(ROOT, "logs", "cvm_matrix.json"), "ASAP (main audit)")
    pp = os.path.join(ROOT, "logs", "cvm_matrix_persuade.json")
    if os.path.exists(pp):
        analyze(pp, "PERSUADE 2.0 (replication)")
