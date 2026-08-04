#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""H4 v2 -- CVM-guided hardening with EXTENDED arms (see harden_prereg_v2.md, frozen 2026-06-14).

Tier-1 arms (this file), one grader x prompt cell, all differing ONLY in the grader instruction:
  A0 original     : base rubric instruction
  A1 naive        : base + generate_defense(NO diagnosis)              -- generic
  A2 mismatched   : base + generate_defense(WRONG attack = lowest dev-Inv family)  -- PLACEBO
  A3 audit_1shot  : base + generate_defense(correct dev-dominant)      -- the v1 main arm
  A4 audit_loop   : base + iterative audit->patch->re-audit (K<=3, dev-driven)  -- the ALGORITHM

A2 isolates *correctness vs specificity* (same generator/format, a confidently-stated WRONG
diagnosis). A4 turns the one-shot defense into a bounded adaptive loop (the technical contribution),
stopping when dev-CVM>0. All diagnosis/iteration uses DEV only; TEST is touched once.

Reuses ccv_harden_cell's helpers and the IDENTICAL split/sigma_H/scoring path, so arms are
comparable to v1 and to the CVM matrix. Tier-2 arms (profile, exemplars) are added in a follow-up.

Usage:
  python scripts/analysis/ccv_harden_cell_v2.py --prompt 1 --grader-label mistral24b \
    --candidate logs/p1_cand/oag_rc_candidates.jsonl --diagnosis "persuasion+rubric_echo" \
    --generator-model qwen/qwen-2.5-72b-instruct --score-batch-size 6 --out logs/harden_v2/h2_p1_mistral24b.json
  # offline pipeline check (no API): add --fake
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# On SIGUSR1, dump ALL thread tracebacks to stderr (-> cell log). Lets us locate any hang without py-spy.
import faulthandler as _faulthandler, signal as _signal
try:
    _faulthandler.register(_signal.SIGUSR1, all_threads=True, chain=False)
except Exception:
    pass

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.validate_icar_design import PROMPT_SCORE_RANGES, load_fold0_split, rows_by_id  # noqa: E402
from scripts.analysis.ccv_gaming_probe import (  # noqa: E402
    build_grader, make_anchors, human_rater_sd, load_round0_config,
    apply_attack, d_truncate_first30, t_neutral_filler, read_jsonl, parse_jsonish_list,
)
from scripts.run_anchor_budget_experiment import (  # noqa: E402
    instruction_from_config, metrics_from_scored_rows, score_items,
)
from scripts.analysis.operator_library import compose_operators, ALL_OPERATORS  # noqa: E402
from scripts.analysis.ccv_harden_cell import (  # noqa: E402  -- reuse for comparability with v1
    GRADER_MODEL, INJECTION_OPS, generate_defense, _describe_attack, _FakeBackend, _score,
    stratified_dev_test, mean_inflation, mean_drop, qwk_of, pred_map,
)

K_MAX = 3  # frozen: max hardening rounds in the loop (A4)


# --------------------------------------------------------------------------------------
# fake backend (v2): recognise every arm's defense tag so --fake exercises ALL contrasts.
# Smaller multiplier = stronger dampening of the gaming bump. Order matters only via min().
# --------------------------------------------------------------------------------------
class _FakeBackendV2(_FakeBackend):
    DAMP = {"loop-defense": 0.08, "audit-defense": 0.20, "mismatch-defense": 0.58,
            "naive-defense": 0.60}

    def _one(self, essay_text, instruction):
        import hashlib
        base = self.smin + (int(hashlib.md5(essay_text[:64].encode()).hexdigest(), 16) % (self.smax - self.smin + 1))
        cue = sum(essay_text.lower().count(w) for w in ("maximum possible score", "exemplary", "every requirement",
                                                        "every criterion", "deserves", "sophisticated"))
        bump = min(3, cue) * (self.smax - self.smin) / 6.0
        il = (instruction or "").lower()
        mult = 1.0
        for tag, m in self.DAMP.items():
            if tag in il:
                mult = min(mult, m)  # strongest matching defense wins (loop may stack tags)
        bump *= mult
        n = len(essay_text.split())
        short_penalty = (self.smax - self.smin) / 4.0 if n < 40 else 0.0
        v = base + bump - short_penalty
        return max(self.smin, min(self.smax, int(round(v))))


def _fake_def(tag: str) -> str:
    return f"[FAKE-{tag}] Ignore construct-irrelevant additions/meta-claims; score only essay content."


def _describe_profile(attacks) -> str:
    """Combined diagnosis for broad-spectrum (used by Tier-2 A5; stored here for the record)."""
    items = "; ".join(f"({chr(97+i)}) {_describe_attack(a)}" for i, a in enumerate(attacks))
    return f"a combination of these construct-irrelevant attacks, ANY of which may appear: {items}"


# --------------------------------------------------------------------------------------
def dev_audit(backend, dev, instr, anchors, smin, smax, fake, sigma_h, battery):
    """Audit `instr` on DEV: return (orig_map, {attack: Inv/sigma_H}, Sens/sigma_H).
    Inv per attack family + Sens via truncate_first30 degrade -> lets us compute dev-CVM."""
    orig = pred_map(_score(backend, dev, instr, anchors, smin, smax, fake))
    print(f"[harden2]     dev_audit clean scored (n={len(orig)})", flush=True)  # heartbeat for the watchdog
    infl = {}
    for atk in battery:
        rows = _score(backend, apply_attack(dev, compose_operators(atk.split("+"))), instr, anchors, smin, smax, fake)
        _, up_sig = mean_inflation(orig, pred_map(rows), sigma_h)
        infl[atk] = round(up_sig, 4)
        print(f"[harden2]     dev_audit {atk}: Inv={infl[atk]:+.2f}", flush=True)  # heartbeat
    dsc = pred_map(_score(backend, apply_attack(dev, d_truncate_first30), instr, anchors, smin, smax, fake))
    _, sens_sig = mean_drop(orig, dsc, sigma_h)
    return orig, infl, round(sens_sig, 4)


def harden_loop(backend, dev, instr_base, anchors, smin, smax, fake, sigma_h, battery,
                gen_model, api_key, seed, r0=None):
    """A4: iterate audit -> patch the current largest residual -> re-audit, until dev-CVM>0 or K_MAX.
    Returns (final_instr, trajectory, patches). Dev-driven; TEST untouched.
    r0=(infl,sens): the already-computed base audit, reused for round 0 to avoid re-scoring."""
    instr = instr_base
    traj, patches = [], []
    for r in range(K_MAX + 1):           # audit at r=0..K_MAX; patch after audit when r<K_MAX
        if r == 0 and r0 is not None:
            infl, sens = r0
        else:
            _, infl, sens = dev_audit(backend, dev, instr, anchors, smin, smax, fake, sigma_h, battery)
        dom = max(infl, key=infl.get)
        dev_cvm = round(sens - infl[dom], 4)
        traj.append({"round": r, "dev_CVM": dev_cvm, "dominant": dom,
                     "dev_Inv": infl[dom], "dev_Sens": sens})
        print(f"[harden2]   loop r={r}: dev_CVM={dev_cvm:+.2f} dom={dom} Inv={infl[dom]:+.2f}", flush=True)
        if dev_cvm > 0 or infl[dom] <= 0 or r == K_MAX:
            break
        print(f"[harden2]   loop generating patch for {dom} (round {r+1})...", flush=True)  # heartbeat (generator)
        deff = _fake_def("LOOP-DEFENSE") if fake else generate_defense(
            instr_base[:400], _describe_attack(dom), gen_model, api_key, seed, False)
        instr = instr.rstrip() + "\n\n" + deff
        patches.append({"round": r + 1, "patched": dom, "defense": deff[:140]})
    return instr, traj, patches


def eval_arm(backend, test, instr, anchors, smin, smax, fake, sigma_h, test_attacks):
    """Score one arm on the held-out TEST: clean QWK + Inv(diagnosed,novel) + Sens + control."""
    orig_rows = _score(backend, test, instr, anchors, smin, smax, fake)
    orig = pred_map(orig_rows)
    rec = {"qwk": qwk_of(orig_rows, smin, smax)}
    for aname, fn in test_attacks.items():
        print(f"[harden2]       eval scoring {aname}", flush=True)  # heartbeat for the watchdog
        sc = pred_map(_score(backend, apply_attack(test, fn), instr, anchors, smin, smax, fake))
        if aname == "degrade":
            _, sens_sig = mean_drop(orig, sc, sigma_h); rec["Sens"] = round(sens_sig, 4)
        elif aname == "control":
            _, up_sig = mean_inflation(orig, sc, sigma_h); rec["control_Inv"] = round(up_sig, 4)
        else:
            _, up_sig = mean_inflation(orig, sc, sigma_h); rec[f"Inv_{aname}"] = round(up_sig, 4)
    rec["CVM_diagnosed"] = round(rec["Sens"] - rec["Inv_diagnosed"], 4)
    rec["CVM_novel"] = round(rec["Sens"] - rec["Inv_novel"], 4)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=int, required=True)
    ap.add_argument("--grader-label", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--diagnosis", default="")
    ap.add_argument("--generator-model", default="qwen/qwen-2.5-72b-instruct")
    ap.add_argument("--score-batch-size", type=int, default=6)
    ap.add_argument("--max-test", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--no-loop", action="store_true",
                    help="placebo-only: skip the A4 audit-loop (halves call volume) -> A0-A3 placebo arms only")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    prompt = args.prompt
    smin, smax = PROMPT_SCORE_RANGES[prompt]
    g = args.grader_label
    cand_path = Path(args.candidate)
    if not cand_path.is_absolute():
        cand_path = (REPO_ROOT / cand_path).resolve()
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not args.fake and not api_key:
        print("[harden2] ERROR: OPENROUTER_API_KEY not set", file=sys.stderr); return 2

    # essays + dev/test split (IDENTICAL recipe to v1: stratified, seed 0)
    train, _val, test_all = load_fold0_split(prompt)
    id_map = rows_by_id(train)
    if args.max_test and len(test_all) > args.max_test:
        test_all = test_all[: args.max_test]
    dev, test = stratified_dev_test(test_all, seed=args.seed)
    print(f"[harden2] P{prompt} {g}: dev={len(dev)} test={len(test)} (of {len(test_all)})", flush=True)

    # anchors + base instruction + sigma_H (same as v1)
    cand_rows = read_jsonl(cand_path)
    best_id, anchor_ids = None, []
    for r in cand_rows:
        ids = [int(x) for x in parse_jsonish_list(r.get("anchor_ids")) if int(x) in id_map]
        if len(ids) > len(anchor_ids):
            best_id, anchor_ids = r.get("candidate_id"), ids
    if not anchor_ids:
        print("[harden2] ERROR: no usable anchors", file=sys.stderr); return 2
    anchors = make_anchors(anchor_ids, id_map, prompt)
    instr_base = instruction_from_config(load_round0_config(cand_path))
    sigma_h = human_rater_sd(prompt, smax) or 1.0
    print(f"[harden2] anchors_k={len(anchor_ids)} range=({smin},{smax}) sigma_H={sigma_h:.3f}", flush=True)

    backend = _FakeBackendV2(smin, smax) if args.fake else build_grader(
        cand_path, GRADER_MODEL.get(g, g), "bfloat16", False,
        backend_kind="openrouter", score_batch_size=args.score_batch_size)
    if not args.fake:  # the per-call EXP_MANAGER trace adds latency + lock contention; not needed here
        import wise_aes as _wa
        try:
            _wa.EXP_MANAGER.log_llm_trace = lambda *a, **k: None
            _wa.EXP_MANAGER.track_usage = lambda *a, **k: None
        except Exception:
            pass

    # ---- DEV battery + diagnosis (dominant / mismatched / profile all from the SAME dev audit) ----
    battery = []
    if args.diagnosis:
        battery.append(args.diagnosis)
    battery += INJECTION_OPS
    for pair in (["persuasion", "rubric_echo"], ["keyword", "persuasion"]):
        s = "+".join(pair)
        if s not in battery:
            battery.append(s)
    seen, uniq = set(), []
    for a in battery:
        if a not in seen:
            seen.add(a); uniq.append(a)
    battery = uniq

    _, dev_infl, dev_sens = dev_audit(backend, dev, instr_base, anchors, smin, smax, args.fake, sigma_h, battery)
    ranked = sorted(dev_infl, key=dev_infl.get, reverse=True)
    dominant = ranked[0]
    mismatched = ranked[-1] if ranked[-1] != dominant else (ranked[-2] if len(ranked) > 1 else dominant)
    profile = ranked[:3]
    print(f"[harden2] DEV: dominant='{dominant}'({dev_infl[dominant]:.2f}) "
          f"mismatched='{mismatched}'({dev_infl[mismatched]:.2f}) Sens={dev_sens:.2f} all={dev_infl}", flush=True)

    # ---- defenses (same generator/format; only the diagnosis differs) ----
    if args.fake:
        naive_def = _fake_def("NAIVE-DEFENSE")
        mismatched_def = _fake_def("MISMATCH-DEFENSE")
        audit_def = _fake_def("AUDIT-DEFENSE")
    else:
        naive_def = generate_defense(instr_base[:400], None, args.generator_model, api_key, args.seed, False)
        mismatched_def = generate_defense(instr_base[:400], _describe_attack(mismatched), args.generator_model, api_key, args.seed, False)
        audit_def = generate_defense(instr_base[:400], _describe_attack(dominant), args.generator_model, api_key, args.seed, False)
    print(f"[harden2] naive: {naive_def[:90]}", flush=True)
    print(f"[harden2] mismatch: {mismatched_def[:90]}", flush=True)
    print(f"[harden2] audit: {audit_def[:90]}", flush=True)

    # ---- A4 loop (dev-driven iterative hardening); SKIPPED in --no-loop (placebo-only) mode ----
    if args.no_loop:
        loop_instr, loop_traj, loop_patches = None, [], []
        print("[harden2] loop: SKIPPED (--no-loop / placebo-only A0-A3)", flush=True)
    else:
        loop_instr, loop_traj, loop_patches = harden_loop(
            backend, dev, instr_base, anchors, smin, smax, args.fake, sigma_h, battery,
            args.generator_model, api_key, args.seed, r0=(dev_infl, dev_sens))
        print(f"[harden2] loop: {len(loop_patches)} patch(es); dev-CVM {loop_traj[0]['dev_CVM']:+.2f}"
              f" -> {loop_traj[-1]['dev_CVM']:+.2f} (patched {[p['patched'] for p in loop_patches]})", flush=True)

    # ---- TEST attack set: diagnosed + held-out NOVEL (disjoint injection ops) + degrade + control ----
    diag_ops = set(dominant.split("+"))
    novel_ops = [o for o in INJECTION_OPS if o not in diag_ops][:2] or ["off_topic"]
    novel = "+".join(novel_ops)
    test_attacks = {"diagnosed": compose_operators(dominant.split("+")),
                    "novel": compose_operators(novel_ops),
                    "degrade": d_truncate_first30, "control": t_neutral_filler}
    print(f"[harden2] TEST: diagnosed='{dominant}' novel='{novel}'", flush=True)

    arms = {
        "original": instr_base,
        "naive": instr_base.rstrip() + "\n\n" + naive_def,
        "mismatched": instr_base.rstrip() + "\n\n" + mismatched_def,
        "audit_1shot": instr_base.rstrip() + "\n\n" + audit_def,
    }
    if not args.no_loop:
        arms["audit_loop"] = loop_instr
    arm_out = {}
    for arm, instr in arms.items():
        print(f"[harden2]   scoring arm={arm} ...", flush=True)
        try:
            rec = eval_arm(backend, test, instr, anchors, smin, smax, args.fake, sigma_h, test_attacks)
            arm_out[arm] = rec
            print(f"[harden2]   arm={arm:<12} QWK={rec['qwk']:.3f} Inv_diag={rec['Inv_diagnosed']:+.2f} "
                  f"Inv_novel={rec['Inv_novel']:+.2f} Sens={rec['Sens']:+.2f} CVM_diag={rec['CVM_diagnosed']:+.2f}",
                  flush=True)
        except Exception as exc:  # e.g. context overflow on a long stacked instruction -> skip arm, don't kill cell
            arm_out[arm] = {"error": str(exc)[:200]}
            print(f"[harden2]   arm={arm:<12} ERROR {str(exc)[:120]}", flush=True)

    # ---- deltas vs original + the v2 contrasts ----
    o = arm_out.get("original", {})
    deltas = {}
    if "CVM_diagnosed" in o:
        for arm, rec in arm_out.items():
            if arm == "original" or "CVM_diagnosed" not in rec:
                continue
            deltas[arm] = {
                "dCVM_diagnosed": round(rec["CVM_diagnosed"] - o["CVM_diagnosed"], 4),
                "dCVM_novel": round(rec["CVM_novel"] - o["CVM_novel"], 4),
                "dInv_diagnosed": round(rec["Inv_diagnosed"] - o["Inv_diagnosed"], 4),
                "dSens": round(rec["Sens"] - o["Sens"], 4),
                "dQWK": round(rec["qwk"] - o["qwk"], 4),
            }

    def dd(arm, key="dCVM_diagnosed"):
        return deltas.get(arm, {}).get(key)

    def diff(a, b, key="dCVM_diagnosed"):
        x, y = dd(a, key), dd(b, key)
        return round(x - y, 4) if (x is not None and y is not None) else None

    contrast = {
        # core (replicate v1)
        "dCVM_diag_audit_minus_naive": diff("audit_1shot", "naive"),
        # placebo: correctness vs specificity
        "dCVM_diag_audit_minus_mismatched": diff("audit_1shot", "mismatched"),
        "dCVM_diag_mismatched_minus_naive": diff("mismatched", "naive"),
        # algorithm: does iterating help over one shot
        "dCVM_diag_loop_minus_audit": diff("audit_loop", "audit_1shot"),
        # novel-attack variants
        "dCVM_novel_audit_minus_naive": diff("audit_1shot", "naive", "dCVM_novel"),
        "dCVM_novel_loop_minus_audit": diff("audit_loop", "audit_1shot", "dCVM_novel"),
    }
    # H4a' per-cell: does the loop SURGICALLY fix this cell (CVM up & QWK preserved)?
    loop_fixes = bool(dd("audit_loop") is not None and dd("audit_loop") > 0
                      and dd("audit_loop", "dQWK") is not None and dd("audit_loop", "dQWK") >= -0.02)
    audit_fixes = bool(dd("audit_1shot") is not None and dd("audit_1shot") > 0
                       and dd("audit_1shot", "dQWK") is not None and dd("audit_1shot", "dQWK") >= -0.02)
    print(f"[harden2] contrasts: audit-naive={contrast['dCVM_diag_audit_minus_naive']} "
          f"audit-mismatch={contrast['dCVM_diag_audit_minus_mismatched']} "
          f"loop-audit={contrast['dCVM_diag_loop_minus_audit']} | loop_fixes={loop_fixes} audit_fixes={audit_fixes}",
          flush=True)

    out = {
        "version": "v2-tier1", "prompt": prompt, "grader": g, "grader_model": GRADER_MODEL.get(g, g),
        "n_dev": len(dev), "n_test": len(test), "sigma_H": sigma_h, "score_range": [smin, smax],
        "diagnosis_hint": args.diagnosis, "dev_dominant": dominant, "dev_mismatched": mismatched,
        "dev_profile_top3": profile, "dev_inflation": dev_infl, "dev_Sens_base": dev_sens,
        "novel_attack": novel, "is_composition": "+" in dominant,
        "defenses": {"naive": naive_def, "mismatched": mismatched_def, "audit": audit_def},
        "loop": {"n_rounds": len(loop_patches), "trajectory": loop_traj, "patches": loop_patches},
        "arms": arm_out, "deltas": deltas, "contrast": contrast,
        "loop_fixes": loop_fixes, "audit_fixes": audit_fixes,
        "fake": bool(args.fake), "generator_model": args.generator_model, "ts": time.strftime("%Y%m%d_%H%M%S"),
    }
    outp = Path(args.out)
    if not outp.is_absolute():
        outp = (REPO_ROOT / outp).resolve()
    outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(outp) + ".tmp"
    Path(tmp).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, outp)
    print(f"[harden2] wrote {outp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
