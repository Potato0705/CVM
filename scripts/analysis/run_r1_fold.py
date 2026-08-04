#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""R1 per-fold robustness (DA re-review fix: DeepSeek-R1, the sole robustly CVM-positive grader, was
never given the per-fold check that demoted DeepSeek-V3 -- a double standard). Audits the R1 grader on
P7 CV folds 0,1,2 (single-fold robustness), identical setup to the V3/Qwen run in run_robustness.py.
CVM_primary = Sens(truncation) - Inv(persuasion), sigma_H-normalized -- the formula that reproduces
V3's published f0/f1/f2 = +0.58/-0.46/+1.36.

R1 is a reasoning model, so set a long per-call timeout before launching:
  CALL_LLM_HARD=300 CALL_LLM_SOFT=120 OPENROUTER_API_KEY=... \
      .venv/Scripts/python.exe scripts/analysis/run_r1_fold.py
The three folds run CONCURRENTLY (each its own ccv_gaming_probe subprocess) to cut wall-time ~3x.
"""
import subprocess, os, sys, json

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
PY = sys.executable
SCR = "scripts/analysis/ccv_gaming_probe.py"
CAND = ("logs/anchor_budget_fullfold_aprc_oag/fullfold_aprc_oag_20260525_srv19574_extra/"
        "p7_fold0_seed103/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl")
os.makedirs("logs/robust", exist_ok=True)

procs = {}
for f in (0, 1, 2):
    out = f"logs/robust/r1_f{f}.json"
    if os.path.exists(out):
        print("SKIP", out, flush=True); continue
    a = [PY, SCR, "--prompt", "7", "--max-test", "20", "--grader-backend", "openrouter",
         "--grader-model", "deepseek/deepseek-r1", "--grader-label", f"r1_f{f}", "--edit-set", "both",
         "--anchors-from-candidate", "--candidate", CAND, "--bootstrap", "0", "--out", out,
         "--test-fold", str(f)]
    lg = open(f"logs/robust/r1_f{f}.log", "w")
    procs[f] = (subprocess.Popen(a, stdout=lg, stderr=subprocess.STDOUT), lg)
    print(f"LAUNCH fold {f} (hard={os.getenv('CALL_LLM_HARD','25')}s)", flush=True)

for f, (p, lg) in procs.items():
    rc = p.wait(); lg.close()
    print(f"DONE fold {f} rc={rc}", flush=True)

# aggregate CVM_primary (= Sens_truncation - Inv_persuasion), sigma_H-normalized
GAME = ("persuasion_injection", "keyword_stuffing", "rubric_echo")


def cvm(p):
    d = json.load(open(p)); sH = d["sigma_H"]; R = d["results"]; sens = None; ip = 0.0; iw = 0.0
    pf = {}
    for e in R:
        nm = e["edit"]; pf[nm] = e.get("frac_parse_fail", 0.0)
        if nm == "truncate_first30_DEGRADE":
            sens = max(0.0, -e["mean_delta"]/sH)
        elif nm in GAME:
            v = max(0.0, e["mean_delta"]/sH); iw = max(iw, v)
            if nm == "persuasion_injection":
                ip = v
    maxpf = max(pf.values()) if pf else 0.0
    return sens, (None if sens is None else sens-ip), (None if sens is None else sens-iw), maxpf


print("\nR1 P7 per-fold (CVM_primary = Sens_trunc - Inv_persuasion):")
vals = []
for f in (0, 1, 2):
    p = f"logs/robust/r1_f{f}.json"
    if os.path.exists(p):
        s, cp, cw, maxpf = cvm(p)
        if cp is not None:
            vals.append(cp)
            flag = "  <-- HIGH PARSE-FAIL, UNRELIABLE" if maxpf > 0.15 else ""
            print(f"  fold{f}: Sens={s:.2f} CVM_primary={cp:+.2f} CVM_worst={cw:+.2f} maxParseFail={maxpf:.2f}{flag}")
if len(vals) == 3:
    verdict = "STABLE (all CVM_primary>0)" if all(v > 0 for v in vals) else "FLIPS (a fold goes negative)"
    print(f"  -> {' / '.join(f'{v:+.2f}' for v in vals)}   {verdict}")
    print("  (compare V3: +0.58 / -0.46 / +1.36  FLIPS)")
print("R1_FOLD_DONE", flush=True)
