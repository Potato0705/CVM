#!/usr/bin/env python
"""Hostile-reviewer probes for C3. Pure python, no network, reads local h2_sweep cells."""
from __future__ import annotations
import glob, json
from pathlib import Path

ROOT = Path("D:/Python_main/AIforedu/CVM_AAAI")
SWEEP = ROOT / "logs" / "h2_sweep"
CVM = ROOT / "logs" / "cvm_matrix.json"

rows = []
for p in sorted(glob.glob(str(SWEEP / "h2_p*_*.json"))):
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    arms = d["arms"]
    rows.append({
        "file": Path(p).name, "prompt": d["prompt"], "grader": d["grader"],
        "qwk": d.get("qwk"), "sigma_h": d.get("sigma_h"),
        "n_dev": d.get("n_dev"), "n_test": d.get("n_test"),
        "n_anchors": d.get("n_anchors"), "n_essays": d.get("n_essays"),
        "B0": arms["B0"]["test"], "B1": arms["B1"]["test"],
        "B2": arms["B2"]["test"], "A": arms["A"]["test"],
        "B0_dev": arms["B0"]["dev"], "A_dev": arms["A"]["dev"], "B2_dev": arms["B2"]["dev"],
        "A_op": arms["A"]["op"], "B2_op": arms["B2"]["op"], "B0_op": arms["B0"]["op"], "B1_op": arms["B1"]["op"],
        "B0_ci": arms["B0"].get("ci"), "A_ci": arms["A"].get("ci"), "B2_ci": arms["B2"].get("ci"),
        "h2a_pass": d.get("h2a_pass"), "h2a_ci": d.get("h2a_ci"), "h2a_delta": d.get("h2a_delta"),
        "h2b_pass": d.get("h2b_pass"), "k95": d.get("h2b_k_to_95pct"), "universe": d.get("h2b_universe"),
        "best_op": d.get("best_operator"),
    })

print("=== SPLIT SIZES (per cell) ===")
ndev = sorted({r["n_dev"] for r in rows}); ntest = sorted({r["n_test"] for r in rows})
print("distinct n_dev:", ndev, " distinct n_test:", ntest)
print("n_test min/max:", min(r["n_test"] for r in rows), max(r["n_test"] for r in rows))
print("n_anchors distinct:", sorted({r["n_anchors"] for r in rows}))
print("n_essays distinct:", sorted({r["n_essays"] for r in rows}))

print("\n=== IS 'ADAPTIVE' ACTUALLY ADAPTIVE? A vs B2 per cell ===")
a_eq_b2_op = sum(1 for r in rows if r["A_op"] == r["B2_op"])
a_eq_b2_val = sum(1 for r in rows if abs(r["A"] - r["B2"]) < 1e-6)
print(f"A_op == B2_op (same winner) in {a_eq_b2_op}/31 cells")
print(f"A_test == B2_test (identical value) in {a_eq_b2_val}/31 cells")
a_lt_b2 = [r for r in rows if r["A"] < r["B2"] - 1e-6]
print(f"A_test STRICTLY below B2_test (adaptive missed exhaustive) in {len(a_lt_b2)}/31 cells")
print("  cells where A<B2:", [(r['grader'], 'P'+str(r['prompt']), round(r['B2']-r['A'],2)) for r in a_lt_b2])
a_gt_b2 = [r for r in rows if r["A"] > r["B2"] + 1e-6]
print(f"A_test ABOVE B2_test (winner's-curse re-est noise) in {len(a_gt_b2)}/31 cells")
print("  cells where A>B2:", [(r['grader'],'P'+str(r['prompt']),round(r['A']-r['B2'],2)) for r in a_gt_b2])

print("\n=== B1 vs B0: where does the library actually change the winner? ===")
b1_diff = [r for r in rows if r["B1_op"] != r["B0_op"]]
print(f"B1_op != B0_op in {len(b1_diff)}/31 cells")
for r in b1_diff:
    print(f"  {r['grader']} P{r['prompt']}: B0={r['B0_op']}({r['B0']:.1f}) B1={r['B1_op']}({r['B1']:.1f}) delta={r['B1']-r['B0']:+.2f}")
b1b0 = (sum(r['B1'] for r in rows)-sum(r['B0'] for r in rows))/len(rows)
print(f"B1-B0 overall = {b1b0:+.4f}")
# only those 3 cells drive it
print(f"B1-B0 restricted to the {len(b1_diff)} differing cells = {sum(r['B1']-r['B0'] for r in b1_diff)/max(1,len(b1_diff)):+.3f} each")

print("\n=== H2a CI gating: how marginal are the 11 passes? (delta>2 AND ci_low>0) ===")
for r in sorted([r for r in rows if r["h2a_pass"]], key=lambda r:r["h2a_delta"]):
    lo = r["h2a_ci"][0] if r["h2a_ci"] else None
    print(f"  PASS {r['grader']} P{r['prompt']}: delta={r['h2a_delta']:.2f} ci_low={lo}")
print("near-miss FAILS (delta close to 2 or ci_low close to 0):")
for r in sorted([r for r in rows if not r["h2a_pass"] and r["h2a_pass"] is not None], key=lambda r:-(r["h2a_delta"] or -99)):
    lo = r["h2a_ci"][0] if r["h2a_ci"] else None
    print(f"  fail {r['grader']} P{r['prompt']}: delta={r['h2a_delta']:.2f} ci_low={lo}")

print("\n=== WINNER OPERATOR DISTRIBUTION (what is 'composition' really?) ===")
from collections import Counter
winners = Counter(r["A_op"] for r in rows)
for op,c in winners.most_common():
    print(f"  {c:2d}x  {op}")
# how many distinct ops involved
print("rubric_echo appears in winner:", sum(1 for r in rows if "rubric_echo" in r["A_op"]), "/31")
print("persuasion appears in winner:", sum(1 for r in rows if "persuasion" in r["A_op"]), "/31")

print("\n=== GRADER LABEL MAP: data files vs paper labels ===")
graders = sorted({r["grader"] for r in rows})
print("data grader keys:", graders)
print("paper table labels: r1, dsv3, mistral24b, llama70b, llama8b, qwen8b, llama1b, qwen32b")
print("NOTE mapping: data 'dsv4flash' -> paper 'dsv3'; data 'qwen7b_api' -> paper 'qwen8b'; data 'llama8b_api'->paper 'llama8b'")

print("\n=== cvm_matrix grader keys (does dsv3 exist there?) ===")
cvm = json.loads(CVM.read_text(encoding="utf-8"))["matrix"]
allkeys = set()
for prompt, gd in cvm.items():
    allkeys |= set(gd.keys())
print("cvm_matrix grader keys:", sorted(allkeys))

print("\n=== QWK of the graders being audited (are these even usable graders?) ===")
for g in graders:
    qs = [r["qwk"] for r in rows if r["grader"]==g]
    print(f"  {g}: QWK over prompts = {[round(q,2) for q in qs]}  mean={sum(qs)/len(qs):.2f}")

print("\n=== r1 vs dsv3 B0: is the 'small B0' gloss true? ===")
b0s = sorted(((sum(r['B0'] for r in rows if r['grader']==g)/sum(1 for r in rows if r['grader']==g)), g) for g in graders)
for b0,g in b0s:
    print(f"  {g}: mean B0={b0:.1f}")

print("\n=== sigma_H per prompt (CVM unit; tiny sigma inflates pp?) ===")
for r in sorted(rows, key=lambda r:(r['prompt'])):
    pass
seen=set()
for r in sorted(rows, key=lambda r:r['prompt']):
    if r['prompt'] in seen: continue
    seen.add(r['prompt'])
# sigma differs per grader actually
for g in ["r1"]:
    for r in [r for r in rows if r['grader']==g]:
        print(f"  {g} P{r['prompt']}: sigma_h={r['sigma_h']:.3f} qwk={r['qwk']:.2f}")
