#!/usr/bin/env python
"""C3 audit part 2: figure-c3 scatter coords, B2 universe size, Spearman correlations,
per-grader B0 table values, h2b semantics cross-check."""
from __future__ import annotations
import glob, json
from pathlib import Path

ROOT = Path("D:/Python_main/AIforedu/CVM_AAAI")
SWEEP = ROOT / "logs" / "h2_sweep"
CVM = ROOT / "logs" / "cvm_matrix.json"


def spearman(x, y):
    def rank(a):
        idx = sorted(range(len(a)), key=lambda i: a[i])
        r = [0.0] * len(a)
        i = 0
        while i < len(a):
            j = i
            while j + 1 < len(a) and a[idx[j + 1]] == a[idx[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[idx[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    n = len(x)
    mx = sum(rx) / n; my = sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx) ** 0.5
    vy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (vx * vy)


rows = []
for p in sorted(glob.glob(str(SWEEP / "h2_p*_*.json"))):
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    arms = d["arms"]
    rows.append({
        "prompt": d["prompt"], "grader": d["grader"],
        "B0": arms["B0"]["test"], "A": arms["A"]["test"],
        "A_op": arms["A"]["op"], "B2_op": arms["B2"]["op"],
        "h2b_pass": d.get("h2b_pass"), "k95": d.get("h2b_k_to_95pct"),
        "universe": d.get("h2b_universe"),
        "history_test": d.get("history_test", {}),
    })

# --- B2 universe: number of distinct operators evaluated in history_test (singles+pairs) ---
# paper App says "78-operator B2 universe"
universe_sizes = sorted({len(r["history_test"]) for r in rows})
hist_lens = {r["grader"] + "_p" + str(r["prompt"]): len(r["history_test"]) for r in rows}
# h2b_universe field distribution
h2b_universe_vals = sorted({r["universe"] for r in rows})

# --- per grader B0 and A-B0 (table h2-decomp) ---
per = {}
for g in sorted({r["grader"] for r in rows}):
    gr = [r for r in rows if r["grader"] == g]
    per[g] = {"mean_B0": round(sum(r["B0"] for r in gr) / len(gr), 1),
              "mean_A_minus_B0": round(sum(r["A"] - r["B0"] for r in gr) / len(gr), 2)}

# --- single-op mean CVM per grader ---
cvm = json.loads(CVM.read_text(encoding="utf-8"))["matrix"]
gcvm = {}
for prompt, gd in cvm.items():
    for g, cell in gd.items():
        gcvm.setdefault(g, []).append(cell["cvm"])
mean_cvm = {g: round(sum(v) / len(v), 2) for g, v in gcvm.items()}

# --- Figure c3 scatter: x = single-op mean CVM, y = per-grader mean (A-B0) ---
# Map h2 grader keys to cvm keys (both use dsv4flash, r1, etc.)
fig_pts = []
for g in per:
    if g in mean_cvm:
        fig_pts.append((g, mean_cvm[g], per[g]["mean_A_minus_B0"]))
fig_pts.sort(key=lambda t: -t[2])

# Paper figc3 invalid (red) coords: (-1.85,5.79)(-1.12,5.02)(-1.97,3.57)(-1.60,3.25)(-2.41,0.97)(-1.46,0.63)
# valid (green): (1.25,7.57)(0.44,7.54)
paper_fig = {
    "mistral24b": (-1.85, 5.79), "llama70b": (-1.12, 5.02), "llama8b_api": (-1.97, 3.57),
    "qwen7b_api": (-1.60, 3.25), "llama1b": (-2.41, 0.97), "qwen32b": (-1.46, 0.63),
    "r1": (1.25, 7.57), "dsv4flash": (0.44, 7.54),
}

# --- Spearman: B0 vs (A-B0) per grader (paper rho=-0.69) ---
gB0 = [per[g]["mean_B0"] for g in sorted(per)]
gGain = [per[g]["mean_A_minus_B0"] for g in sorted(per)]
rho_b0_gain = spearman(gB0, gGain)
# Spearman: single-op CVM vs gain (paper rho=+0.62)
order = sorted(per)
gCVM = [mean_cvm[g] for g in order]
rho_cvm_gain = spearman(gCVM, [per[g]["mean_A_minus_B0"] for g in order])

# --- h2b: which cells reach >=95% (k95 not None) vs fail (paper: 19/24) ---
h2b_reached = [r for r in rows if isinstance(r.get("k95"), int) and r.get("universe")]
h2b_eval = [r for r in rows if r.get("h2b_pass") is not None]
n_h2b_pass = sum(bool(r["h2b_pass"]) for r in h2b_eval)

out = {
    "B2_universe_distinct_history_test_sizes": universe_sizes,
    "h2b_universe_field_vals": h2b_universe_vals,
    "max_history_test_len": max(len(r["history_test"]) for r in rows),
    "per_grader_B0_and_gain": per,
    "single_op_mean_cvm": mean_cvm,
    "figure_c3_recomputed_points": fig_pts,
    "figure_c3_paper_points": paper_fig,
    "figure_c3_match": {g: (round(mean_cvm[g], 2) == paper_fig[g][0] and
                            round(per[g]["mean_A_minus_B0"], 2) == paper_fig[g][1])
                        for g in paper_fig if g in per},
    "spearman_B0_vs_gain": round(rho_b0_gain, 3),
    "spearman_cvm_vs_gain": round(rho_cvm_gain, 3),
    "h2b_n_pass": n_h2b_pass, "h2b_n_eval": len(h2b_eval),
    "h2b_n_reached_95pct_k95_notnull": len(h2b_reached),
}
print(json.dumps(out, indent=2, default=float))
