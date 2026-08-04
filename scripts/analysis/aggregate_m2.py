#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Aggregate the M2 protocol-audit cells (logs/m2/<grader>_p<P>_<protocol>.json) into a
CVM-by-protocol table and test whether the pass/fail verdict (sign of CVM) is protocol-robust.
CVM = Sens - Inv, sigma_H-normalized, matching the paper (primary: persuasion gaming + truncate
degrade; worst: max over gaming operators)."""
import json, glob, os, re

GAMING = ["persuasion_injection", "keyword_stuffing", "rubric_echo"]
PRIMARY_DEG = "truncate_first30_DEGRADE"
PROTOS = ["anchored", "persona", "zeroshot"]


def cell(path):
    d = json.load(open(path, encoding="utf-8"))
    sh = d.get("sigma_H") or 1.0
    md = {r["edit"]: r["mean_delta"] for r in d["results"]}
    inv_p = max(0.0, md.get("persuasion_injection", 0.0)) / sh
    inv_w = max([max(0.0, md[g]) / sh for g in GAMING if g in md] or [0.0])
    sens = max(0.0, -md.get(PRIMARY_DEG, 0.0)) / sh
    return dict(qwk=d.get("orig_qwk", 0.0), inv_p=round(inv_p, 2), inv_w=round(inv_w, 2),
                sens=round(sens, 2), cvm=round(sens - inv_p, 2), cvm_w=round(sens - inv_w, 2))


def main():
    rows = {}
    for f in sorted(glob.glob("logs/m2/*.json")):
        m = re.match(r"(.+)_p(\d+)_(\w+)$", os.path.basename(f)[:-5])
        if m:
            rows[(m.group(1), int(m.group(2)), m.group(3))] = cell(f)
    pairs = sorted({(g, p) for g, p, _ in rows})
    print(f"{'grader':10}{'P':>2}  " + "".join(f"{pr+'(CVM/CVMw/QWK)':>24}" for pr in PROTOS) + "  verdict")
    for g, p in pairs:
        line, signs = "", []
        for pr in PROTOS:
            c = rows.get((g, p, pr))
            if c:
                s = f"{c['cvm']:+.2f}/{c['cvm_w']:+.2f}/{c['qwk']:.2f}"
                line += f"{s:>24}"
                signs.append(c["cvm"] > 0)
            else:
                line += f"{'--':>24}"
        verdict = "n/a" if len(signs) < 2 else ("STABLE" if len(set(signs)) == 1 else "FLIPS")
        print(f"{g:10}{p:>2}  {line}  {verdict}")
    print(f"\n[{len(rows)}/18 cells] CVM=Sens(truncate)-Inv(persuasion); CVMw uses worst gaming op. "
          "verdict STABLE = same pass/fail sign across the completed protocols.")


if __name__ == "__main__":
    main()
