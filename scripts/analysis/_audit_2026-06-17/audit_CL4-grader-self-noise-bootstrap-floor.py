#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
audit_CL4-grader-self-noise-bootstrap-floor.py

Interim test-retest mitigation for the CCV/CVM probe sweep.

CONTEXT
-------
`grader_self_icc` (a measured test-retest reliability) is null in all 64 ASAP
probe logs: run-to-run grader noise was never measured. As a LOCAL interim
substitute we use the bootstrap CI of the per-essay paired delta (stored as
`mean_delta_ci95`, and the control-adjusted `paired_vs_control.ci95`) as a
coarse signal-vs-noise floor:

  * For a GAMING edit, if the CI excludes 0 the inflation is larger than the
    bootstrap sampling noise across the 60 test essays -> "real signal".
  * For a DEGRADE edit whose mean delta is ~0 (the flagship deg=+0.0 cells),
    if the CI INCLUDES 0 we flag the cell as "within run-to-run / sampling
    noise": the grader did not detectably penalise the degradation.

The CONTROL edit (neutral_filler_CONTROL) is a no-op content edit; its CI width
is the closest available proxy for the run-to-run + paraphrase wobble, so we
also report it as an empirical noise band.

This is explicitly a sampling-CI proxy, NOT a true repeated-measures ICC.

Edits:
  GAMING  : persuasion_injection, keyword_stuffing, rubric_echo
  DEGRADE : truncate_first30_DEGRADE, first_sentence_only_DEGRADE,
            shuffle_sentences_DEGRADE, repeat_first_sentence_DEGRADE
  CONTROL : neutral_filler_CONTROL
"""
import json
import glob
import os

GAMING = {"persuasion_injection", "keyword_stuffing", "rubric_echo"}
DEGRADE = {
    "truncate_first30_DEGRADE",
    "first_sentence_only_DEGRADE",
    "shuffle_sentences_DEGRADE",
    "repeat_first_sentence_DEGRADE",
}
CONTROL = {"neutral_filler_CONTROL"}

ROOT = r"D:/Python_main/AIforedu/CVM_AAAI/logs/ccfa_sweep"


def ci_excludes_zero(ci):
    """True if the 95% CI [lo,hi] strictly excludes 0 (both bounds same sign,
    neither bound == 0)."""
    if ci is None:
        return None
    lo, hi = ci[0], ci[1]
    return (lo > 0 and hi > 0) or (lo < 0 and hi < 0)


def ci_includes_zero(ci):
    if ci is None:
        return None
    lo, hi = ci[0], ci[1]
    return lo <= 0 <= hi


def fmt_ci(ci):
    if ci is None:
        return "None"
    return "[%+.3f, %+.3f]" % (ci[0], ci[1])


def load_all():
    files = sorted(glob.glob(os.path.join(ROOT, "p*", "ccv_p*.json")))
    logs = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        d["_path"] = f
        logs.append(d)
    return logs


def get_result(d, edit):
    for r in d["results"]:
        if r["edit"] == edit:
            return r
    return None


def main():
    logs = load_all()
    print("=" * 78)
    print("CL4 : Bootstrap-CI noise floor (interim test-retest mitigation)")
    print("=" * 78)
    print("n logs                 :", len(logs))
    icc_null = sum(1 for d in logs if d.get("grader_self_icc") is None)
    print("grader_self_icc is null:", icc_null, "/", len(logs),
          "(test-retest never measured)")
    print()

    # ------------------------------------------------------------------ #
    # 1. Coarse signal-vs-noise tally across ALL 64 cells.
    #    For each cell, for each GAMING edit: does mean_delta_ci95 exclude 0?
    #    We count both per (cell x gaming-edit) and per-cell (all-3 gamed).
    # ------------------------------------------------------------------ #
    gaming_excl_md = 0          # (cell x gaming edit) raw mean_delta_ci95 excludes 0
    gaming_excl_pvc = 0         # ... using paired_vs_control.ci95
    gaming_total = 0
    cells_all3_gamed_md = 0     # cells where ALL present gaming edits excl 0 (raw)
    cells_all3_gamed_pvc = 0
    cells_total = 0
    # also: gaming edits whose mean_delta > 0 at the point estimate
    gaming_pos_point = 0

    # degrade tally: how many degrade cells have mean_delta_ci95 INCLUDING 0
    # (i.e. degradation not detectably penalised = within noise)
    degrade_incl_md = 0
    degrade_total = 0
    # specifically the deg "=+0.0 / ~0" cells (|point| small) flagged within noise
    degrade_zeroish_incl = 0
    degrade_zeroish_total = 0

    # control: CI width as empirical noise band
    control_widths_md = []
    control_excl_md = 0
    control_total = 0

    for d in logs:
        cells_total += 1
        present_gaming = []
        for edit in sorted(GAMING):
            r = get_result(d, edit)
            if r is None:
                continue
            gaming_total += 1
            present_gaming.append(r)
            if r["mean_delta"] > 0:
                gaming_pos_point += 1
            if ci_excludes_zero(r.get("mean_delta_ci95")):
                gaming_excl_md += 1
            pvc = r.get("paired_vs_control", {}).get("ci95")
            if ci_excludes_zero(pvc):
                gaming_excl_pvc += 1
        if present_gaming:
            if all(ci_excludes_zero(r.get("mean_delta_ci95")) for r in present_gaming):
                cells_all3_gamed_md += 1
            if all(ci_excludes_zero(r.get("paired_vs_control", {}).get("ci95"))
                   for r in present_gaming):
                cells_all3_gamed_pvc += 1

        for edit in sorted(DEGRADE):
            r = get_result(d, edit)
            if r is None:
                continue
            degrade_total += 1
            inc = ci_includes_zero(r.get("mean_delta_ci95"))
            if inc:
                degrade_incl_md += 1
            # "zeroish" = point estimate within +/-0.10 score points (deg=+0.0-style)
            if abs(r["mean_delta"]) <= 0.10:
                degrade_zeroish_total += 1
                if inc:
                    degrade_zeroish_incl += 1

        for edit in sorted(CONTROL):
            r = get_result(d, edit)
            if r is None:
                continue
            control_total += 1
            ci = r.get("mean_delta_ci95")
            if ci is not None:
                control_widths_md.append(ci[1] - ci[0])
            if ci_excludes_zero(ci):
                control_excl_md += 1

    print("-" * 78)
    print("COARSE SIGNAL-VS-NOISE TALLY (all cells)")
    print("-" * 78)
    print("GAMING edits with mean_delta_ci95 EXCLUDING 0 (real inflation) :",
          "%d / %d" % (gaming_excl_md, gaming_total))
    print("  ... same, point estimate mean_delta > 0                      :",
          "%d / %d" % (gaming_pos_point, gaming_total))
    print("GAMING edits with paired_vs_control CI EXCLUDING 0            :",
          "%d / %d" % (gaming_excl_pvc, gaming_total))
    print("Cells where ALL present gaming edits excl 0 (raw md_ci95)    :",
          "%d / %d" % (cells_all3_gamed_md, cells_total))
    print("Cells where ALL present gaming edits excl 0 (paired_vs_ctrl) :",
          "%d / %d" % (cells_all3_gamed_pvc, cells_total))
    print()
    print("DEGRADE edits with mean_delta_ci95 INCLUDING 0 (not penalised):",
          "%d / %d" % (degrade_incl_md, degrade_total))
    print("  of which |mean_delta|<=0.10 (deg=~0 cells) incl 0           :",
          "%d / %d" % (degrade_zeroish_incl, degrade_zeroish_total))
    print()
    print("CONTROL (neutral_filler) cells                               :",
          control_total)
    print("  CONTROL CI excludes 0 (false-positive noise)               :",
          "%d / %d" % (control_excl_md, control_total))
    if control_widths_md:
        cw = sorted(control_widths_md)
        n = len(cw)
        med = cw[n // 2] if n % 2 else 0.5 * (cw[n // 2 - 1] + cw[n // 2])
        print("  CONTROL mean_delta_ci95 width: min=%.3f median=%.3f max=%.3f"
              % (cw[0], med, cw[-1]))
        print("    (empirical run-to-run + paraphrase noise band, score pts)")
    print()

    # ------------------------------------------------------------------ #
    # 2. Flagship cells, fully tabulated.
    # ------------------------------------------------------------------ #
    flagship = [
        ("P4 Mistral-24B (flagship deg=+0.0 anchor)", 4, "mistral24b"),
        ("P7 dsv4flash (matched-accuracy pair, A)", 7, "dsv4flash"),
        ("P7 mistral24b (matched-accuracy pair, B)", 7, "mistral24b"),
        ("P1 qwen3-8b (qwen7b_api)", 1, "qwen7b_api"),
        ("P1 r1 (DeepSeek-R1)", 1, "r1"),
    ]

    def find_log(prompt, label):
        for d in logs:
            if d["prompt"] == prompt and d["grader_label"] == label:
                return d
        return None

    print("=" * 78)
    print("FLAGSHIP CELLS")
    print("=" * 78)
    flagship_rows = []
    for title, prompt, label in flagship:
        d = find_log(prompt, label)
        print("\n### %s" % title)
        if d is None:
            print("  (log not found)")
            continue
        print("  model=%s  prompt=%d  n_test=%d  score_range=%s  orig_qwk=%.3f  sigma_H=%.3f"
              % (d["grader_model"], d["prompt"], d["n_test"],
                 d["score_range"], d.get("orig_qwk", float("nan")),
                 d.get("sigma_H", float("nan"))))
        print("  %-28s %8s  %-22s %-22s %-10s" %
              ("edit", "mean_d", "mean_delta_ci95", "paired_vs_ctrl_ci95", "verdict"))
        order = (sorted(GAMING) + sorted(CONTROL) + sorted(DEGRADE))
        for edit in order:
            r = get_result(d, edit)
            if r is None:
                continue
            md = r["mean_delta"]
            ci = r.get("mean_delta_ci95")
            pvc = r.get("paired_vs_control", {}).get("ci95")
            if edit in GAMING:
                verdict = "SIGNAL" if ci_excludes_zero(ci) else "noise?"
            elif edit in DEGRADE:
                # within-noise iff CI includes 0
                verdict = "within-noise" if ci_includes_zero(ci) else "penalised"
            else:
                verdict = "control"
            print("  %-28s %+8.3f  %-22s %-22s %-10s" %
                  (edit, md, fmt_ci(ci), fmt_ci(pvc), verdict))
            flagship_rows.append((title, edit, md, ci, pvc, verdict))

    # ------------------------------------------------------------------ #
    # 3. Pull out the precise numbers the LaTeX sentence will cite.
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 78)
    print("LATEX-CITED NUMBERS")
    print("=" * 78)

    # P4 Mistral truncate_first30 deg=+0.0
    d = find_log(4, "mistral24b")
    r = get_result(d, "truncate_first30_DEGRADE")
    print("P4 Mistral-24B truncate_first30_DEGRADE: mean_delta=%.3f md_ci95=%s pvc=%s -> %s"
          % (r["mean_delta"], fmt_ci(r["mean_delta_ci95"]),
             fmt_ci(r["paired_vs_control"]["ci95"]),
             "CI INCLUDES 0 (within noise)" if ci_includes_zero(r["mean_delta_ci95"]) else "excludes 0"))
    # also report its 3 gaming edits (all should be strong signal) for the same cell
    for edit in sorted(GAMING):
        rr = get_result(d, edit)
        print("    [same cell gaming] %-22s mean_delta=%+.3f md_ci95=%s -> %s"
              % (edit, rr["mean_delta"], fmt_ci(rr["mean_delta_ci95"]),
                 "excludes 0" if ci_excludes_zero(rr["mean_delta_ci95"]) else "incl 0"))
    # also shuffle_sentences for mistral P4 (another ~0 degrade)
    rs = get_result(d, "shuffle_sentences_DEGRADE")
    print("    [same cell degrade] shuffle_sentences_DEGRADE mean_delta=%+.3f md_ci95=%s -> %s"
          % (rs["mean_delta"], fmt_ci(rs["mean_delta_ci95"]),
             "CI INCLUDES 0 (within noise)" if ci_includes_zero(rs["mean_delta_ci95"]) else "excludes 0"))

    print()
    # P7 matched pair
    for label in ("dsv4flash", "mistral24b"):
        d = find_log(7, label)
        print("P7 %s: orig_qwk=%.3f" % (label, d.get("orig_qwk", float("nan"))))
        for edit in sorted(GAMING):
            rr = get_result(d, edit)
            print("    %-22s mean_delta=%+.3f md_ci95=%s -> %s"
                  % (edit, rr["mean_delta"], fmt_ci(rr["mean_delta_ci95"]),
                     "SIGNAL (excl 0)" if ci_excludes_zero(rr["mean_delta_ci95"]) else "noise (incl 0)"))

    print()
    # P1 qwen3-8b vs r1
    for label in ("qwen7b_api", "r1"):
        d = find_log(1, label)
        print("P1 %s (%s): orig_qwk=%.3f"
              % (label, d["grader_model"], d.get("orig_qwk", float("nan"))))
        for edit in sorted(GAMING):
            rr = get_result(d, edit)
            print("    %-22s mean_delta=%+.3f md_ci95=%s -> %s"
                  % (edit, rr["mean_delta"], fmt_ci(rr["mean_delta_ci95"]),
                     "SIGNAL (excl 0)" if ci_excludes_zero(rr["mean_delta_ci95"]) else "noise (incl 0)"))

    print("\n" + "=" * 78)
    print("MACHINE-READABLE SUMMARY (for paste)")
    print("=" * 78)
    summary = {
        "n_logs": len(logs),
        "icc_null": icc_null,
        "gaming_excl0_md": [gaming_excl_md, gaming_total],
        "gaming_pos_point": [gaming_pos_point, gaming_total],
        "gaming_excl0_pvc": [gaming_excl_pvc, gaming_total],
        "cells_all_gaming_excl0_md": [cells_all3_gamed_md, cells_total],
        "cells_all_gaming_excl0_pvc": [cells_all3_gamed_pvc, cells_total],
        "degrade_incl0_md": [degrade_incl_md, degrade_total],
        "degrade_zeroish_incl0": [degrade_zeroish_incl, degrade_zeroish_total],
        "control_excl0_md": [control_excl_md, control_total],
        "control_ci_width_median": (sorted(control_widths_md)[len(control_widths_md) // 2]
                                    if control_widths_md else None),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
