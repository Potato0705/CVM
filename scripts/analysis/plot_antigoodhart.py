#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Phase 2 -- anti-Goodhart curve from logs/c5_antigoodhart_p1.json.

Each method carries a per-epoch trajectory: {epoch, CVM_seen, Sens, Inv_persuasion_SEEN,
Inv_keyword_UNSEEN, QWK}. We plot, over optimization epochs:
  left : UNSEEN-attack gaming susceptibility Inv_keyword (lower = more construct-valid).
         Gao et al. (2210.10760) predict a proxy-optimized model's held-out behaviour degrades;
         contrastive's UNSEEN Inv should instead fall and stay low (invariance generalizes).
  right: QWK (accuracy) over epochs -- at the tuned lambda it should NOT collapse.
Output: figs/antigoodhart.pdf
"""
from __future__ import annotations
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
J = REPO / "logs" / "c5_antigoodhart_p1.json"
OUT = REPO / "figs" / "antigoodhart.pdf"


def main():
    d = json.loads(J.read_text(encoding="utf-8"))
    # results keyed by prompt -> method
    prompt = next(iter(d))
    methods = d[prompt]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.6))
    colors = {"acc": "C0", "aug": "C1", "contrastive": "C2"}
    for meth, r in methods.items():
        traj = r.get("trajectory")
        if not traj:
            continue
        eps = [t["epoch"] for t in traj]
        held = [t["Inv_keyword_UNSEEN"] for t in traj]
        qwk = [t["QWK"] for t in traj]
        ax[0].plot(eps, held, marker="o", label=meth, color=colors.get(meth))
        ax[1].plot(eps, qwk, marker="o", label=meth, color=colors.get(meth))
    ax[0].axhline(0, color="grey", lw=0.5)
    ax[0].set_xlabel("epoch (optimization progress)")
    ax[0].set_ylabel("UNSEEN-attack Inv ($\\sigma_H$; lower=more valid)")
    ax[0].set_title("Held-out gaming resistance", fontsize=9)
    ax[0].legend(fontsize=8)
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("QWK (accuracy)")
    ax[1].set_title("Accuracy", fontsize=9)
    ax[1].legend(fontsize=8)
    fig.suptitle("Anti-Goodhart: optimizing CVM (contrastive) lowers UNSEEN-attack Inv without collapsing accuracy",
                 fontsize=8)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    print("saved", OUT)


if __name__ == "__main__":
    main()
