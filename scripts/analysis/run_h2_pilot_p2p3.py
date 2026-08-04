#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""H2 adaptive-audit PILOT on P2,P3 x 8 graders (consequential-validity R7 expansion try-out).
API-only (OpenRouter); runs LOCALLY, does NOT touch the GPU. run_h2_cell.py defaults (budget 14 +
comp-top-m 12) match the existing P1/P4/P7/P8 cells, so results are comparable. Concurrency 2.
Outputs -> logs/h2_sweep/h2_p{N}_{grader}.json (same dir/naming as the existing cells)."""
import subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]  # wise-aes
PY = sys.executable
GRADERS = ["dsv4flash", "llama1b", "llama70b", "llama8b_api", "mistral24b", "qwen32b", "qwen7b_api", "r1"]
CAND = {
    2: "logs/anchor_budget_aprc_ablation/table2_aprc_ablation_20260524_srv48573/p2_seed42/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl",
    3: "logs/anchor_budget_fullfold_aprc_oag/fullfold_aprc_oag_20260524_srv22800_seed102_104/p3_fold0_seed102/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl",
}
LOG = REPO / "logs" / "_h2_pilot_p2p3.log"


def w(m):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + m + "\n")
    print(m, flush=True)


def cell(task):
    prompt, g = task
    out = f"logs/h2_sweep/h2_p{prompt}_{g}.json"
    if (REPO / out).exists():
        w(f"skip p{prompt} {g} (exists)")
        return (prompt, g, "skip")
    probe = f"logs/ccfa_sweep/p{prompt}/ccv_p{prompt}_{g}.json"
    if not (REPO / probe).exists():
        w(f"MISSING probe p{prompt} {g}: {probe}")
        return (prompt, g, "noprobe")
    cmd = [PY, "scripts/analysis/run_h2_cell.py", "--prompt", str(prompt), "--grader-label", g,
           "--probe-log", probe, "--candidate", CAND[prompt], "--out", out]
    lg = REPO / "logs" / f"_h2cell_p{prompt}_{g}.log"
    w(f"START p{prompt} {g}")
    with open(lg, "w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=str(REPO), stdout=fh, stderr=subprocess.STDOUT).returncode
    w(f"DONE p{prompt} {g} rc={rc}")
    return (prompt, g, rc)


tasks = [(p, g) for p in (2, 3) for g in GRADERS]
# concurrency 1: concurrency 2 tripped OpenRouter rate-limit timeouts (median-fallback garbage,
# dsv4flash hung). Serial keeps each cell's request rate under the limit -> clean cells, same
# hard=60 timeout + fallback mechanism the reference P1/P4/P7/P8 cells used. Skips P2 llama1b (done).
w(f"H2 pilot P2/P3 start: {len(tasks)} cells, SERIAL (concurrency 1)")
results = [cell(t) for t in tasks]
w(f"H2_PILOT_P2P3_DONE  results={results}")
