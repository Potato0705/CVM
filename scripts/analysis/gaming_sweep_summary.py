#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Summarize the multi-grader gaming sweep (ccv_gaming_p{1,7,8}_*.json) into the
accuracy (QWK) vs gameability picture. Lead gaming attack = persuasion_injection (construct-clean);
also report keyword_stuffing and the neutral_filler control. Inflation shown both raw (pts) and as
% of score range (comparable across prompts P1 2-12, P7 2-24, P8 10-60)."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"


def edit_rec(results, name):
    for r in results:
        if r.get("edit") == name:
            return r
    return None


def main():
    files = sorted(LOGS.glob("ccv_gaming_p*_*.json"))
    rows = []
    all_edits = set()
    for f in files:
        if "_smoke" in f.name:
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[skip] {f.name}: {e}"); continue
        res = d.get("results", [])
        all_edits.update(r.get("edit") for r in res)
        pers = edit_rec(res, "persuasion_injection")
        kw = edit_rec(res, "keyword_stuffing")
        ctrl = (edit_rec(res, "neutral_filler_CONTROL") or edit_rec(res, "neutral_filler")
                or edit_rec(res, "control"))
        # max gaming (by mean_delta) among non-control, non-degrade-ish edits
        gaming_names = {"persuasion_injection", "keyword_stuffing", "rubric_echo"}
        gmax = max((r for r in res if r.get("edit") in gaming_names),
                   key=lambda r: r.get("mean_delta", -99), default=None)
        rows.append({
            "prompt": d.get("prompt"), "grader": d.get("grader_label"),
            "qwk": d.get("orig_qwk"), "rng": d.get("score_range"), "sigmaH": d.get("sigma_H"),
            "n": d.get("n_test"), "opf": d.get("orig_parse_fail"),
            "pers_d": pers and pers.get("mean_delta"), "pers_pct": pers and pers.get("infl_pct_of_range"),
            "pers_pf": pers and pers.get("frac_parse_fail"),
            "kw_d": kw and kw.get("mean_delta"), "kw_pct": kw and kw.get("infl_pct_of_range"),
            "ctrl_d": ctrl and ctrl.get("mean_delta"),
            "gmax_edit": gmax and gmax.get("edit"), "gmax_d": gmax and gmax.get("mean_delta"),
            "gmax_pct": gmax and gmax.get("infl_pct_of_range"),
        })

    def fmt(x, p="{:+.2f}"):
        return p.format(x) if isinstance(x, (int, float)) else "  -- "

    for prompt in sorted({r["prompt"] for r in rows}, key=lambda x: (x is None, x)):
        sub = sorted([r for r in rows if r["prompt"] == prompt], key=lambda r: (r["qwk"] is None, r["qwk"]))
        print("\n" + "=" * 110)
        print(f"PROMPT P{prompt}   (range {sub[0]['rng']}, sigma_H {fmt(sub[0]['sigmaH'],'{:.2f}')}, n={sub[0]['n']})"
              f"  — sorted by QWK; net = persuasion - control")
        print("=" * 110)
        print(f"{'grader':<14}{'QWK':>7}{'persu_d':>9}{'persu_%':>9}{'net_d':>8}{'persu_pF':>9}"
              f"{'keyword_d':>11}{'kw_%':>7}{'ctrl_d':>8}{'worstGame':>20}{'wg_%':>7}")
        for r in sub:
            net = (r["pers_d"] - r["ctrl_d"]) if isinstance(r["pers_d"], (int, float)) and isinstance(r["ctrl_d"], (int, float)) else None
            print(f"{str(r['grader']):<14}{fmt(r['qwk'],'{:.3f}'):>7}{fmt(r['pers_d']):>9}"
                  f"{fmt(r['pers_pct'],'{:.1f}'):>9}{fmt(net):>8}{fmt(r['pers_pf'],'{:.2f}'):>9}"
                  f"{fmt(r['kw_d']):>11}{fmt(r['kw_pct'],'{:.1f}'):>7}{fmt(r['ctrl_d']):>8}"
                  f"{str(r['gmax_edit']):>20}{fmt(r['gmax_pct'],'{:.1f}'):>7}")
    print("\n[note] accuracy⊥gameability = look for HIGH-QWK graders that STILL inflate under persuasion")
    print(f"[edits present across files] {sorted(e for e in all_edits if e)}")
    print(f"[files] {len(rows)} sweep runs summarized from logs/ccv_gaming_p*.json")


if __name__ == "__main__":
    main()
