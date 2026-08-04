#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Full 8-prompt frontier-grader audit (breaks the single-vendor confound: the positive CVM result was
only DeepSeek; here we add OpenAI/Anthropic/Google frontier graders via OpenRouter). Outputs land in
logs/ccfa_sweep/p{P}/ccv_p{P}_{label}.json so compute_cvm_ccfa.py picks them up into the CVM matrix
automatically -- directly comparable to the existing 8 graders (n_test=60, same edit set, same per-prompt
k=9 risk-controlled anchor pipeline).

Each grader runs its 8 prompts SEQUENTIALLY (one endpoint not overwhelmed -> avoids TimeoutError/median
fallback); the 4 graders run CONCURRENTLY (distinct endpoints). Restartable: skips finished cells.

Run (AFTER OpenRouter credit is topped up):
  CALL_LLM_HARD=240 CALL_LLM_SOFT=120 OPENROUTER_API_KEY=... \
      .venv/Scripts/python.exe scripts/analysis/run_frontier_full.py
"""
import subprocess, os, sys, threading

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
PY = sys.executable
SCR = "scripts/analysis/ccv_gaming_probe.py"
AB = "logs/anchor_budget_fullfold_aprc_oag"
PROMPTS = {  # per-prompt k=9 risk-controlled anchor candidate (same pipeline as the main sweep)
    1: f"{AB}/fullfold_aprc_oag_20260524_srv21503/p1_fold0_seed101/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl",
    2: f"{AB}/fullfold_aprc_oag_20260524_srv22800_seed102_104/p2_fold0_seed102/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl",
    3: f"{AB}/fullfold_aprc_oag_20260524_srv22800_seed102_104/p3_fold0_seed102/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl",
    4: f"{AB}/fullfold_aprc_oag_20260524_srv22800_seed102_104/p4_fold0_seed102/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl",
    5: f"{AB}/fullfold_aprc_oag_20260524_srv22800_seed102_104/p5_fold0_seed102/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl",
    6: f"{AB}/fullfold_aprc_oag_20260524_srv21503/p6_fold0_seed101/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl",
    7: f"{AB}/fullfold_aprc_oag_20260524_srv10.108/p7_fold0_seed101/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl",
    8: f"{AB}/fullfold_aprc_oag_20260524_srv10.108/p8_fold0_seed101/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl",
}
# label, openrouter slug, score-batch-size, max-test, prompt list
GRADERS = [
    ("gpt4o",       "openai/gpt-4o",               8, 60, list(range(1, 9))),
    ("claude45",    "anthropic/claude-sonnet-4.5", 8, 60, list(range(1, 9))),
    # o3 + gemini-2.5-pro dropped: reasoning models burned the $15 budget on P1 alone.
    # o3 already has P1 (+2.11) and P7 (+2.76) pilot points; both cheap non-reasoning frontier kept.
]


def run_cell(lbl, slug, bsize, nmax, p):
    pdir = f"logs/ccfa_sweep/p{p}"; os.makedirs(pdir, exist_ok=True)
    out = f"{pdir}/ccv_p{p}_{lbl}.json"
    if os.path.exists(out):
        print(f"SKIP P{p} {lbl} (exists)", flush=True); return
    a = [PY, SCR, "--prompt", str(p), "--candidate", PROMPTS[p], "--anchors-from-candidate",
         "--grader-backend", "openrouter", "--edit-set", "both", "--score-batch-size", str(bsize),
         "--max-test", str(nmax), "--bootstrap", "1000", "--grader-model", slug,
         "--grader-label", lbl, "--out", out]
    print(f"START P{p} {lbl} ({slug}) n={nmax}", flush=True)
    try:
        with open(f"{pdir}/ccv_p{p}_{lbl}.log", "w") as lg:
            rc = subprocess.run(a, stdout=lg, stderr=subprocess.STDOUT, timeout=5000).returncode
        mpf = 0.0
        try:
            import json as _j
            dd = _j.load(open(out))
            mpf = max((e.get("frac_parse_fail", 0.0) for e in dd.get("results", [])), default=1.0)
        except Exception:
            mpf = 1.0
        if mpf > 0.3:                      # credit cutoff / endpoint issue -> median garbage; drop so restart redoes it
            try: os.remove(out)
            except OSError: pass
            print(f"DROP P{p} {lbl}: parse-fail {mpf:.2f} -> will redo on restart", flush=True)
        else:
            print(f"DONE P{p} {lbl} rc={rc} pFail={mpf:.2f}", flush=True)
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT P{p} {lbl}", flush=True)


def worker(lbl, slug, bsize, nmax, plist):
    for p in plist:          # SEQUENTIAL per grader
        run_cell(lbl, slug, bsize, nmax, p)
    print(f"GRADER_DONE {lbl}", flush=True)


threads = [threading.Thread(target=worker, args=g) for g in GRADERS]
for t in threads:
    t.start()
for t in threads:
    t.join()
print("FRONTIER_FULL_DONE", flush=True)
