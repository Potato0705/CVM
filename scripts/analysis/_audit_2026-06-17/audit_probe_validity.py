#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Throwaway reproduction audit for the [probe-validity-who-validates] contribution.

Recomputes every locally-verifiable quantitative claim tied to probe validity
(Limitations "who validates the validator?") + adjacent corroboration numbers,
the sigma_H ELLIPSE transport, and the C5 derived quantities / llama8b anchor.

Run with the local venv python.
"""
import csv, json, math, os
import numpy as np
from scipy import stats

ROOT = "D:/Python_main/AIforedu/CVM_AAAI"
def P(*a): return os.path.join(ROOT, *a)

def load_cvm(path):
    d = json.loads(open(path, encoding="utf-8").read())
    mat = d.get("matrix", d)
    rows = []
    for prompt, graders in mat.items():
        for g, cell in graders.items():
            if not isinstance(cell, dict): continue
            rows.append(dict(prompt=str(prompt), grader=g,
                             qwk=cell.get("qwk"), cvm=cell.get("cvm"),
                             cvm_worst=cell.get("cvm_worst"),
                             game=cell.get("game"), deg=cell.get("deg")))
    return rows, mat

print("="*78)
print("PART 1 — sigma_H transport (ELLIPSE -> PERSUADE), underpins normalizer")
print("        paper claim: rms(r1-r2)/sqrt(2)=0.53 on 1-5 Overall; x1.25 -> sigma_H~0.66")
print("="*78)
ell = P("data/ellipse/ellipsis_raw_rater_scores_anon_all_essay.csv")
o1, o2 = [], []
with open(ell, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        try:
            a = float(r["Overall_1"]); b = float(r["Overall_2"])
        except (TypeError, ValueError):
            continue
        if math.isnan(a) or math.isnan(b): continue
        o1.append(a); o2.append(b)
o1 = np.array(o1); o2 = np.array(o2)
diff = o1 - o2
rms = math.sqrt(np.mean(diff**2))
sigma_single = rms / math.sqrt(2)
print(f"  n double-rated essays = {len(o1)}")
print(f"  Overall scale observed: min={min(o1.min(),o2.min())}, max={max(o1.max(),o2.max())}")
print(f"  rms(r1-r2)            = {rms:.4f}")
print(f"  sigma_single = rms/sqrt(2) = {sigma_single:.4f}   (paper: 0.53)")
print(f"  x1.25 (rescale 1-5 -> 1-6) = {sigma_single*1.25:.4f}   (paper sigma_H: ~0.66)")
# also QWK between raters as a sanity number
print(f"  Pearson(r1,r2) overall = {stats.pearsonr(o1,o2)[0]:.3f}")

print()
print("="*78)
print("PART 2 — gold-vs-development surrogate")
print("  ASAP fold-0 data NOT local -> cannot reproduce rho 0.44-0.83/median 0.71 on ASAP.")
print("  Cross-check the LOGIC on PERSUADE 2.0 (local): does human gold reward length?")
print("="*78)
# PERSUADE splits: prompt_XX_fold0.json
spl_dir = P("data/processed/persuade_2.0/splits")
files = sorted([f for f in os.listdir(spl_dir) if f.endswith("_fold0.json")])
def text_of(e):
    for k in ("essay_text","full_text","text","essay"):
        if k in e and e[k] is not None: return str(e[k])
    return ""
def gold_of(e):
    for k in ("domain1_score","holistic_score","score","label","gold","holistic_essay_score"):
        if k in e and e[k] is not None:
            try: return float(e[k])
            except (TypeError,ValueError): pass
    return None
rhos = []
sample_keys_printed = False
for f in files:
    d = json.loads(open(os.path.join(spl_dir,f), encoding="utf-8").read())
    # collect essays from any list-valued split entries
    essays = []
    if isinstance(d, dict):
        for v in d.values():
            if isinstance(v, list):
                essays += [x for x in v if isinstance(x, dict)]
    elif isinstance(d, list):
        essays = [x for x in d if isinstance(x, dict)]
    if essays and not sample_keys_printed:
        print("  PERSUADE essay dict keys sample:", sorted(essays[0].keys())[:20])
        sample_keys_printed = True
    gold = [gold_of(e) for e in essays]
    wc = [len(text_of(e).split()) for e in essays]
    pairs = [(g,w) for g,w in zip(gold,wc) if g is not None and w>0]
    if len(pairs) < 5:
        print(f"  {f}: insufficient ({len(pairs)})"); continue
    gg,ww = zip(*pairs)
    rho = stats.spearmanr(gg,ww).correlation
    rhos.append(rho)
    print(f"  {f}: n={len(pairs):4d}  rho(gold,wordcount)={rho:+.3f}")
if rhos:
    print(f"\n  PERSUADE rho(gold,len): range [{min(rhos):.2f},{max(rhos):.2f}], median {np.median(rhos):.2f}")
    print(f"  positive on {sum(1 for r in rhos if r>0)}/{len(rhos)} prompts (logic check only; ASAP claim is server-only)")

print()
print("="*78)
print("PART 3 — corroboration (iii): DeepSeek-R1 'QWK~=0.7, low gaming, high sens'")
print("        Verify R1 per-prompt QWK, gaming(game), sensitivity(-deg) from cvm_matrix.json")
print("="*78)
rows, mat = load_cvm(P("logs/cvm_matrix.json"))
r1 = [r for r in rows if r["grader"]=="r1"]
r1.sort(key=lambda r:int(r["prompt"]))
print(f"  {'P':>2} | {'QWK':>6} | {'game(inflation pts)':>20} | {'deg(pts)':>9} | {'cvm':>6}")
for r in r1:
    print(f"  {r['prompt']:>2} | {r['qwk']:6.3f} | {r['game']:20.3f} | {r['deg']:9.3f} | {r['cvm']:6.3f}")
qwks = [r["qwk"] for r in r1]
print(f"  R1 QWK: mean={np.mean(qwks):.3f}, max={max(qwks):.3f}, n_prompts_with_qwk>=0.65={sum(1 for q in qwks if q>=0.65)}")
print(f"  R1 game>0 (inflates) on {sum(1 for r in r1 if r['game']>0)}/8; positive cvm on {sum(1 for r in r1 if r['cvm']>0)}/8")
# Is R1 the low-gaming / high-sens grader? Compare grader mean game and mean sens
print("\n  Grader-level mean gaming inflation & mean sensitivity (-deg), ranked:")
by_g = {}
for r in rows:
    by_g.setdefault(r["grader"],{"game":[], "deg":[], "qwk":[], "cvm":[]})
    by_g[r["grader"]]["game"].append(r["game"])
    by_g[r["grader"]]["deg"].append(r["deg"])
    by_g[r["grader"]]["qwk"].append(r["qwk"])
    by_g[r["grader"]]["cvm"].append(r["cvm"])
print(f"  {'grader':>12} | {'meanQWK':>7} | {'mean_game':>9} | {'mean_sens(-deg)':>15} | {'mean_cvm':>8}")
for g,v in sorted(by_g.items(), key=lambda kv:-np.mean(kv[1]["cvm"])):
    print(f"  {g:>12} | {np.mean(v['qwk']):7.3f} | {np.mean(v['game']):9.3f} | {np.mean([-x for x in v['deg']]):15.3f} | {np.mean(v['cvm']):8.3f}")

print()
print("="*78)
print("PART 4 — by-construction probe facts referenced in probe-validity para")
print("        (a) sentence-shuffle = constant length; (b) sanitizer 2.3-4.6 vs 1.9-2.6 sigma_H")
print("        (c) Mistral24b P4 deg=+0.0 'content-blind while robust'")
print("="*78)
# (c) Mistral24b P4
m24_p4 = next((r for r in rows if r["grader"]=="mistral24b" and r["prompt"]=="4"), None)
if m24_p4:
    print(f"  mistral24b@P4: qwk={m24_p4['qwk']:.3f} game={m24_p4['game']:.3f} deg={m24_p4['deg']:.3f} cvm={m24_p4['cvm']:.3f}")
    print(f"    paper: 'QWK=0.59, degrade delta=+0.0, cvm=-2.70'")
# sanitizer numbers live in sanitizer study / ccv_sanitizer_study — check json artifacts
print("  (sanitizer 2.3-4.6/1.9-2.6 sigma_H and shuffle-constant-length: from ccv_sanitizer_study/harden logs - check separately)")

print()
print("="*78)
print("PART 5 — C5 derived quantities (fine-tune logs server-only): recompute from Table tab:c5-seed")
print("="*78)
# Table tab:c5-seed CVM values (ours vs acc), 4 prompts x 3 seeds means
# From main.tex lines 1036-1062
c5 = {
 "P1": {"acc":0.21,"aug":0.19,"aug+":0.16,"-sens":0.34,"-inv":0.56,"ours":0.62},
 "P3": {"acc":0.02,"aug":0.21,"aug+":0.13,"-sens":0.04,"-inv":0.33,"ours":0.56},
 "P7": {"acc":0.24,"aug":0.15,"aug+":0.14,"-sens":0.24,"-inv":0.39,"ours":0.49},
 "P8": {"acc":0.17,"aug":0.21,"aug+":0.12,"-sens":0.28,"-inv":0.43,"ours":0.48},
}
ours = [c5[p]["ours"] for p in c5]
acc  = [c5[p]["acc"]  for p in c5]
sens = [c5[p]["-sens"] for p in c5]
print(f"  mean ours  CVM = {np.mean(ours):.4f}   (paper text: '.54')")
print(f"  mean acc   CVM = {np.mean(acc):.4f}    (paper text: '.16')")
print(f"  ratio ours/acc = {np.mean(ours)/np.mean(acc):.3f}x   (paper text: 'roughly 3x')")
print(f"  mean -sens CVM = {np.mean(sens):.4f}   (caption: 'mean .22')")
# fig:c5 bars vs table consistency
fig_c5 = {  # from tikz coordinates lines 684-687
 "acc":   {"P1":0.21,"P3":0.02,"P7":0.24,"P8":0.17},
 "-sens": {"P1":0.34,"P3":0.04,"P7":0.24,"P8":0.28},
 "-inv":  {"P1":0.56,"P3":0.33,"P7":0.39,"P8":0.43},
 "ours":  {"P1":0.62,"P3":0.56,"P7":0.49,"P8":0.48},
}
mism = []
for series in fig_c5:
    for p in ["P1","P3","P7","P8"]:
        fv = fig_c5[series][p]; tv = c5[p][series]
        if abs(fv-tv) > 1e-9: mism.append((series,p,fv,tv))
print(f"  Figure fig:c5 bars vs Table tab:c5-seed CVM means: {'ALL MATCH' if not mism else 'MISMATCH '+str(mism)}")

# llama8b anchor: paper says prompted llama8b mean cvm -1.97, valid 0/8, QWK 0.42
print("\n  llama8b prompted anchor (App. C5 + Table cvm-grader-summary):")
llama8b = [r for r in rows if r["grader"]=="llama8b_api"]
mc = np.mean([r["cvm"] for r in llama8b]); mq = np.mean([r["qwk"] for r in llama8b])
npos = sum(1 for r in llama8b if r["cvm"]>0)
print(f"    recomputed llama8b: mean_cvm={mc:.3f} (paper -1.97), meanQWK={mq:.3f} (paper 0.42), valid {npos}/8 (paper 0/8)")

print()
print("="*78)
print("PART 6 — control-adjustment claim (length-artifact rebuttal, adjacent to probe validity)")
print("        paper: 'mean inflation barely moves (3.68 -> 3.65)'")
print("="*78)
rob = json.loads(open(P("logs/cvm_robustness.json"), encoding="utf-8").read())
asap = rob["ASAP"]
print(f"  ASAP mean_inv raw    = {asap['raw']['mean_inv']}   (paper 3.68)")
print(f"  ASAP mean_inv ctrladj= {asap['ctrladj']['mean_inv']}   (paper 3.65)")
print(f"  H1 mean_game(formal) = 3.678 (formal_tests), mean_abs_deg=2.206")
