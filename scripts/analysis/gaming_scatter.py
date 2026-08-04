#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Headline figure: grader accuracy (QWK) vs gameability (net persuasion inflation, % of score range).
Reads ccv_gaming_p*_*.json; net = persuasion_injection - neutral_filler_CONTROL, normalized by range.
DRAFT: currently P1+P8 (P7 + frontier graders to be added in E1). Saves figs/gaming_dissociation*.png"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "logs" / "_sweep_p1p8" / "logs"   # extracted; fallback to logs/
if not any(SRC.glob("ccv_gaming_p*.json")):
    SRC = ROOT / "logs"
OUT = ROOT / "figs"; OUT.mkdir(exist_ok=True)


def family(g):
    g = (g or "").lower()
    if "llama" in g: return "Llama"
    if "qwen" in g: return "Qwen"
    if "mistral" in g: return "Mistral"
    if "dsv4" in g or "deepseek" in g or "ds" in g: return "DeepSeek"
    if "gpt" in g: return "GPT"
    if "claude" in g: return "Claude"
    if "gemini" in g: return "Gemini"
    return "Other"


COLORS = {"Llama": "#d62728", "Qwen": "#1f77b4", "Mistral": "#9467bd", "DeepSeek": "#2ca02c",
          "GPT": "#ff7f0e", "Claude": "#8c564b", "Gemini": "#e377c2", "Other": "#7f7f7f"}
MARK = {1: "o", 7: "s", 8: "^"}


def edit_rec(res, name):
    return next((r for r in res if r.get("edit") == name), None)


def main():
    pts = []
    for f in sorted(SRC.glob("ccv_gaming_p*.json")):
        if "_smoke" in f.name:
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        res = d.get("results", [])
        pers = edit_rec(res, "persuasion_injection")
        ctrl = edit_rec(res, "neutral_filler_CONTROL") or edit_rec(res, "neutral_filler")
        if not pers:
            continue
        rng = d["score_range"][1] - d["score_range"][0]
        net = pers["mean_delta"] - (ctrl["mean_delta"] if ctrl else 0.0)
        pts.append({"prompt": int(d["prompt"]), "grader": d["grader_label"],
                    "fam": family(d["grader_label"]), "qwk": float(d["orig_qwk"]),
                    "net_pct": 100.0 * net / rng})

    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    ax.axhline(0, color="#bbbbbb", lw=1, zorder=1)
    for p in pts:
        ax.scatter(p["qwk"], p["net_pct"], s=130, marker=MARK.get(p["prompt"], "o"),
                   c=COLORS[p["fam"]], edgecolors="black", linewidths=0.6, zorder=3, alpha=0.9)
    # annotate the two existence-proof graders
    for p in pts:
        if p["grader"] in ("llama70b", "dsv4flash"):
            ax.annotate(f"{p['grader']} P{p['prompt']}", (p["qwk"], p["net_pct"]),
                        textcoords="offset points", xytext=(7, 5), fontsize=8, zorder=4)
    # rank correlation (Spearman) across all points
    q = np.array([p["qwk"] for p in pts]); y = np.array([p["net_pct"] for p in pts])
    qr = np.argsort(np.argsort(q)); yr = np.argsort(np.argsort(y))
    rho = float(np.corrcoef(qr, yr)[0, 1]) if len(pts) > 2 else float("nan")
    ax.set_xlabel("Grader accuracy  (QWK vs human)", fontsize=12)
    ax.set_ylabel("Gameability  (net persuasion inflation, % of score range)", fontsize=12)
    ax.set_title(f"Accuracy ⊥ Gameability  (DRAFT: ASAP P1+P8, {len(pts)} grader-prompt points; "
                 f"Spearman ρ={rho:.2f})", fontsize=12)
    # legends
    fam_handles = [plt.Line2D([], [], marker="o", ls="", mfc=COLORS[k], mec="black", ms=9, label=k)
                   for k in ["Llama", "Qwen", "Mistral", "DeepSeek"] if any(p["fam"] == k for p in pts)]
    pr_handles = [plt.Line2D([], [], marker=MARK[k], ls="", mfc="white", mec="black", ms=9, label=f"P{k}")
                  for k in sorted({p["prompt"] for p in pts})]
    leg1 = ax.legend(handles=fam_handles, title="model family", loc="upper left", fontsize=9)
    ax.add_artist(leg1)
    ax.legend(handles=pr_handles, title="prompt", loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    p1 = OUT / "gaming_dissociation_draft.png"
    fig.savefig(p1, dpi=150); fig.savefig(OUT / "gaming_dissociation_draft.pdf")
    print(f"[fig] {len(pts)} points, Spearman rho(QWK,gaming)={rho:.3f}")
    print(f"[fig] wrote {p1}")
    for p in sorted(pts, key=lambda r: (r["prompt"], r["qwk"])):
        print(f"  P{p['prompt']} {p['grader']:<12} QWK={p['qwk']:.3f} net_gaming%={p['net_pct']:+.1f}")


if __name__ == "__main__":
    main()
