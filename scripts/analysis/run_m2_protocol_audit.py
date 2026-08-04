#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""M2 (reviewer): the CVM verdict is for a grader-PROTOCOL pair, not the grader alone. Re-run the
gaming/sensitivity audit for representative graders under THREE scoring protocols and test whether
the pass/fail verdict (sign of CVM) is protocol-robust:
  * anchored : paper protocol  (k=19 anchor bank, default rubric instruction)
  * persona  : same anchors, a re-worded ("persona") rubric-instruction TEMPLATE
  * zeroshot : default rubric, NO anchor bank (zero-shot scoring)
Graders via OpenRouter (no GPU): DeepSeek-V3 (a paper PASSER) + Qwen2.5-7B + Llama-3.1-8B (failers).
Each cell writes logs/m2/<label>.json; aggregate_m2.py turns these into the CVM-by-protocol table.

Run:  OPENROUTER_API_KEY=... .venv/Scripts/python.exe scripts/analysis/run_m2_protocol_audit.py
"""
import subprocess, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
PY = sys.executable   # the same interpreter running this driver (absolute path; Windows-safe)
SCR = "scripts/analysis/ccv_gaming_probe.py"
CANDS = {
    7: "logs/anchor_budget_fullfold_aprc_oag/fullfold_aprc_oag_20260525_srv19574_extra/p7_fold0_seed103/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl",
    1: "logs/anchor_budget_fullfold_aprc_oag/fullfold_aprc_oag_20260524_srv21503/p1_fold0_seed101/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl",
}
GRADERS = [("deepseek/deepseek-chat", "dsv3"),            # paper PASSER
           ("qwen/qwen-2.5-7b-instruct", "qwen7b"),       # failer
           ("meta-llama/llama-3.1-8b-instruct", "llama8b")]  # failer
PROTOCOLS = [("anchored", "default", False), ("persona", "persona", False), ("zeroshot", "default", True)]
MAXTEST = 20

os.makedirs("logs/m2", exist_ok=True)
for p in (7, 1):
    for mid, gl in GRADERS:
        for pl, rub, zs in PROTOCOLS:
            out = f"logs/m2/{gl}_p{p}_{pl}.json"
            if os.path.exists(out):
                print("SKIP", out, flush=True); continue
            a = [PY, SCR, "--prompt", str(p), "--max-test", str(MAXTEST), "--grader-backend", "openrouter",
                 "--grader-model", mid, "--grader-label", f"{gl}_{pl}", "--edit-set", "both",
                 "--anchors-from-candidate", "--candidate", CANDS[p], "--bootstrap", "0",
                 "--rubric-variant", rub, "--out", out]
            if zs:
                a.append("--zero-shot")
            print("RUN", out, flush=True)
            try:
                with open(f"logs/m2/{gl}_p{p}_{pl}.log", "w") as lg:
                    rc = subprocess.run(a, stdout=lg, stderr=subprocess.STDOUT, timeout=1500).returncode
                print("END", out, "rc", rc, flush=True)
            except subprocess.TimeoutExpired:
                print("TIMEOUT", out, "(killed after 1500s; no JSON written, retried on rerun)", flush=True)
print("M2_ALL_DONE", flush=True)
