#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Robustness controls (reviewer 'other' #3,#4): (a) TEST-RETEST -- re-run the full audit 3x per
grader on fold 0 (each with --repeat-original 3 for grader self-noise ICC) to report CVM run-to-run
SD; (b) SINGLE-FOLD -- re-run on CV folds 1 and 2 to check the verdict isn't a fold-0 artifact.
Two graders via OpenRouter (no GPU): DeepSeek-V3 (passer) + Qwen2.5-7B (failer), P7, 20 essays.

Run:  OPENROUTER_API_KEY=... .venv/Scripts/python.exe scripts/analysis/run_robustness.py
"""
import subprocess, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
PY = sys.executable
SCR = "scripts/analysis/ccv_gaming_probe.py"
CAND = ("logs/anchor_budget_fullfold_aprc_oag/fullfold_aprc_oag_20260525_srv19574_extra/"
        "p7_fold0_seed103/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl")
GRADERS = [("deepseek/deepseek-chat", "dsv3"), ("qwen/qwen-2.5-7b-instruct", "qwen7b")]
os.makedirs("logs/robust", exist_ok=True)


def run(gl, mid, label, extra):
    out = f"logs/robust/{gl}_{label}.json"
    if os.path.exists(out):
        print("SKIP", out, flush=True); return
    a = [PY, SCR, "--prompt", "7", "--max-test", "20", "--grader-backend", "openrouter",
         "--grader-model", mid, "--grader-label", f"{gl}_{label}", "--edit-set", "both",
         "--anchors-from-candidate", "--candidate", CAND, "--bootstrap", "0", "--out", out] + extra
    print("RUN", out, flush=True)
    try:
        with open(f"logs/robust/{gl}_{label}.log", "w") as lg:
            rc = subprocess.run(a, stdout=lg, stderr=subprocess.STDOUT, timeout=1500).returncode
        print("END", out, "rc", rc, flush=True)
    except subprocess.TimeoutExpired:
        print("TIMEOUT", out, flush=True)


for mid, gl in GRADERS:
    for r in (1, 2, 3):                       # test-retest: 3 full runs on fold 0
        run(gl, mid, f"f0_run{r}", ["--repeat-original", "3"])
    for f in (1, 2):                          # single-fold: folds 1 and 2
        run(gl, mid, f"f{f}", ["--test-fold", str(f)])
print("ROBUST_ALL_DONE", flush=True)
