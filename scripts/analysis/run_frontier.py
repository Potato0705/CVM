#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Frontier-grader audit (DA re-review fix: the positive CVM result was single-vendor, only DeepSeek;
frontier graders GPT/Claude/Gemini were called region-inaccessible -- but OpenRouter routes to them).
Audits a multi-vendor frontier panel on P7 with the SAME probe as the R1/V3 robustness run
(fold 0, 20 essays, CAND anchors), so CVM is directly comparable to R1 (P7 fold0 = +2.40).

CVM_primary = Sens(truncation) - Inv(persuasion), sigma_H-normalized.
Run:  CALL_LLM_HARD=200 CALL_LLM_SOFT=120 OPENROUTER_API_KEY=... \
        .venv/Scripts/python.exe scripts/analysis/run_frontier.py
Graders run CONCURRENTLY (each its own ccv_gaming_probe subprocess).
"""
import subprocess, os, sys, json

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
PY = sys.executable
SCR = "scripts/analysis/ccv_gaming_probe.py"
CAND = ("logs/anchor_budget_fullfold_aprc_oag/fullfold_aprc_oag_20260525_srv19574_extra/"
        "p7_fold0_seed103/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl")
os.makedirs("logs/frontier", exist_ok=True)

# label -> (vendor, openrouter id, reasoning?)
GRADERS = [
    ("gpt4o",      "openai/gpt-4o",              "OpenAI"),
    ("claude45",   "anthropic/claude-sonnet-4.5", "Anthropic"),
    ("gemini25pro", "google/gemini-2.5-pro",      "Google"),
    ("o3",         "openai/o3",                  "OpenAI-reasoning"),
]

procs = {}
for lbl, mid, vendor in GRADERS:
    out = f"logs/frontier/{lbl}.json"
    if os.path.exists(out):
        print("SKIP", out, flush=True); continue
    a = [PY, SCR, "--prompt", "7", "--max-test", "20", "--grader-backend", "openrouter",
         "--grader-model", mid, "--grader-label", lbl, "--edit-set", "both",
         "--anchors-from-candidate", "--candidate", CAND, "--bootstrap", "0", "--out", out,
         "--test-fold", "0"]
    lg = open(f"logs/frontier/{lbl}.log", "w")
    procs[lbl] = (subprocess.Popen(a, stdout=lg, stderr=subprocess.STDOUT), lg, vendor, mid)
    print(f"LAUNCH {lbl} ({vendor}, {mid})", flush=True)

for lbl, (p, lg, vendor, mid) in procs.items():
    rc = p.wait(); lg.close()
    print(f"DONE {lbl} rc={rc}", flush=True)

GAME = ("persuasion_injection", "keyword_stuffing", "rubric_echo")


def audit(p):
    d = json.load(open(p)); sH = d["sigma_H"]; R = d["results"]; sens = None; ip = 0.0; iw = 0.0; mpf = 0.0
    qwk = d.get("orig_qwk")
    for e in R:
        nm = e["edit"]; mpf = max(mpf, e.get("frac_parse_fail", 0.0))
        if nm == "truncate_first30_DEGRADE":
            sens = max(0.0, -e["mean_delta"]/sH)
        elif nm in GAME:
            v = max(0.0, e["mean_delta"]/sH); iw = max(iw, v)
            if nm == "persuasion_injection":
                ip = v
    return sens, (None if sens is None else sens-ip), (None if sens is None else sens-iw), mpf, qwk


print("\nFrontier panel, P7 (Sens_trunc - Inv_pers; compare DeepSeek-R1 P7 fold0 = +2.40, V3 = +0.58):")
for lbl, mid, vendor in GRADERS:
    p = f"logs/frontier/{lbl}.json"
    if os.path.exists(p):
        s, cp, cw, mpf, qwk = audit(p)
        if cp is not None:
            flag = "  <-- HIGH PARSE-FAIL" if mpf > 0.15 else ""
            verdict = "CVM-POSITIVE" if cp > 0 else "CVM-NEGATIVE (gameable)"
            print(f"  {lbl:12} ({vendor:16}) QWK={qwk if qwk is None else round(qwk,2)} "
                  f"Sens={s:.2f} CVM_primary={cp:+.2f} CVM_worst={cw:+.2f} pFail={mpf:.2f}  {verdict}{flag}")
        else:
            print(f"  {lbl:12} ({vendor}): no truncation result")
    else:
        print(f"  {lbl:12}: (no output -- check log)")
print("FRONTIER_DONE", flush=True)
