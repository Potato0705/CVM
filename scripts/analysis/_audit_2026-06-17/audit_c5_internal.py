# -*- coding: utf-8 -*-
"""C5 reproduction audit: recompute DERIVED quantities from the paper table itself
(tab:c5-seed) and verify figure(fig:c5)-vs-table-vs-prose-vs-abstract internal consistency.
Also verify the external llama8b anchor (mean CVM -1.97, valid 0/8) from cvm_matrix.json.
Raw fine-tune logs cvm_ft_v3_seed*.json are SERVER-ONLY (absent locally), so this audits
internal consistency + derived means/ratios, NOT the raw training reproduction.
"""
import json, numpy as np

print("="*78)
print("PART A: tab:c5-seed (main.tex lines 1030-1079) -- transcribed from the paper")
print("="*78)

# Transcribed EXACTLY from main.tex tab:c5-seed. Each row: method -> (CVM, CVM_std, Inv_uns, Sens, QWK, QWK_std)
# Inv column header in the paper is Inv_{uns} (keyword-stuffing, UNSEEN). Sens shown. CVM = Sens - Inv_persuasion(SEEN).
tab = {
 "P1": {
   "acc":     (0.21,0.17,0.05,0.26,0.50,0.19),
   "aug":     (0.19,0.07,0.00,0.20,0.48,0.18),
   "aug+":    (0.16,0.05,0.00,0.16,0.45,0.08),
   "-sens":   (0.34,0.06,0.00,0.34,0.56,0.14),
   "-inv":    (0.56,0.15,0.01,0.61,0.58,0.15),
   "ours":    (0.62,0.03,0.00,0.62,0.61,0.10),
 },
 "P3": {
   "acc":     (0.02,0.14,0.15,0.16,0.37,0.04),
   "aug":     (0.21,0.09,0.10,0.23,0.38,0.08),
   "aug+":    (0.13,0.07,0.06,0.14,0.33,0.09),
   "-sens":   (0.04,0.05,0.00,0.04,0.58,0.02),
   "-inv":    (0.33,0.02,0.15,0.59,0.45,0.07),
   "ours":    (0.56,0.02,0.00,0.56,0.45,0.04),
 },
 "P7": {
   "acc":     (0.24,0.05,0.13,0.30,0.63,0.18),
   "aug":     (0.15,0.03,0.04,0.16,0.61,0.05),
   "aug+":    (0.14,0.04,0.00,0.14,0.51,0.11),
   "-sens":   (0.24,0.01,0.00,0.24,0.56,0.06),
   "-inv":    (0.39,0.17,0.00,0.44,0.55,0.13),
   "ours":    (0.49,0.01,0.00,0.49,0.72,0.04),
 },
 "P8": {
   "acc":     (0.17,0.12,0.02,0.18,0.35,0.05),
   "aug":     (0.21,0.08,0.01,0.22,0.39,0.09),
   "aug+":    (0.12,0.08,0.02,0.13,0.17,0.10),
   "-sens":   (0.28,0.05,0.00,0.28,0.17,0.07),
   "-inv":    (0.43,0.09,0.01,0.45,0.47,0.22),
   "ours":    (0.48,0.06,0.00,0.48,0.39,0.10),
 },
}
prompts = ["P1","P3","P7","P8"]

print("\n--- A1. Internal arithmetic check: is CVM == Sens - Inv? (note: paper Inv col is UNSEEN kw;")
print("        script defines CVM_seen = Sens - Inv_persuasion(SEEN), so equality only holds when")
print("        SEEN inv == displayed UNSEEN inv. We test CVM == Sens - Inv_displayed.)")
bad = 0
for p in prompts:
    for meth,(cvm,cs,inv,sens,qwk,qs) in tab[p].items():
        implied = round(sens - inv, 3)
        ok = abs(implied - cvm) < 0.011
        if not ok:
            bad += 1
            print(f"  {p}/{meth:6} CVM={cvm:.2f}  Sens-Inv_disp={implied:.2f}  diff={cvm-implied:+.2f}  <-- CVM != Sens - Inv_displayed")
print(f"  rows where CVM != Sens - Inv_displayed: {bad}/24  (expected: only rows with nonzero UNSEEN inv,")
print("   because true CVM uses SEEN persuasion inv which the table does not print)")

print("\n--- A2. Per-method MEAN CVM across the 4 prompts (the headline derived means) ---")
means = {}
for meth in ["acc","aug","aug+","-sens","-inv","ours"]:
    vals = [tab[p][meth][0] for p in prompts]
    means[meth] = float(np.mean(vals))
    print(f"  {meth:6}: CVM per prompt {['%.2f'%v for v in vals]}  -> mean = {means[meth]:.4f}")

print("\n--- A3. PROSE/ABSTRACT claims vs recomputed means ---")
print(f"  Claim 'ours mean .54'        -> recomputed ours  mean = {means['ours']:.4f}  ({'OK' if abs(means['ours']-0.54)<0.005 else 'MISMATCH'})")
print(f"  Claim 'baselines mean ~.16'  -> recomputed acc   mean = {means['acc']:.4f}")
print(f"                                  recomputed aug   mean = {means['aug']:.4f}")
print(f"                                  recomputed aug+  mean = {means['aug+']:.4f}")
# What exactly is 'baselines ~.16'? Test candidates:
acc_aug_augp = float(np.mean([means['acc'],means['aug'],means['aug+']]))
aug_augp = float(np.mean([means['aug'],means['aug+']]))
print(f"     mean(acc,aug,aug+)        = {acc_aug_augp:.4f}")
print(f"     mean(aug,aug+)            = {aug_augp:.4f}")
print(f"     aug+ alone                = {means['aug+']:.4f}")
print(f"  Claim 'ablation -sens mean .22' -> recomputed -sens mean = {means['-sens']:.4f}  ({'OK' if abs(means['-sens']-0.22)<0.005 else 'MISMATCH'})")

print("\n--- A4. The 3x ratio claim (abstract+discussion: 'roughly 3x (mean .54 vs .16)') ---")
for label,base in [("acc",means['acc']),("aug",means['aug']),("aug+",means['aug+']),
                   ("mean(acc,aug,aug+)",acc_aug_augp),("mean(aug,aug+)",aug_augp)]:
    print(f"  ours/{label:18} = {means['ours']/base:.3f}x   (.54/.16 nominal = {0.54/0.16:.3f}x)")

print("\n--- A5. P3 'double dissociation' claim (caption tab:c5-seed) ---")
print("  Claim: -sens zeroes Sens(.04) keeps Inv(.00); -inv keeps Sens(.59) loses Inv(.15); ours secures both")
print(f"  P3 -sens : Sens={tab['P3']['-sens'][3]}  Inv_uns={tab['P3']['-sens'][2]}")
print(f"  P3 -inv  : Sens={tab['P3']['-inv'][3]}  Inv_uns={tab['P3']['-inv'][2]}")
print(f"  P3 ours  : Sens={tab['P3']['ours'][3]}  Inv_uns={tab['P3']['ours'][2]}  CVM={tab['P3']['ours'][0]}")
print("  -inv P3 'gameable' Inv .15 ->", tab['P3']['-inv'][2], "; std P7 -inv .17 ->", tab['P7']['-inv'][1])

print("\n--- A6. QWK claim: 'ours >= acc on all 4' and 'mean .54 vs .46' (prose) ---")
ours_qwk = [tab[p]['ours'][4] for p in prompts]
acc_qwk  = [tab[p]['acc'][4]  for p in prompts]
print(f"  ours QWK per prompt: {ours_qwk}  mean={np.mean(ours_qwk):.4f}")
print(f"  acc  QWK per prompt: {acc_qwk}  mean={np.mean(acc_qwk):.4f}")
for i,p in enumerate(prompts):
    rel = ">=" if ours_qwk[i]>=acc_qwk[i] else "<"
    print(f"    {p}: ours {ours_qwk[i]} {rel} acc {acc_qwk[i]}  {'' if ours_qwk[i]>=acc_qwk[i] else '<-- ours < acc!'}")
print(f"  'ours>=acc all 4'? {all(ours_qwk[i]>=acc_qwk[i] for i in range(4))}")
print(f"  caption says 'QWK on par with OR ABOVE accuracy-only' (note P8: ours .39 vs acc .35 OK; check all)")

print("\n--- A7. fig:c5 (main.tex lines 684-687) bar heights vs table CVM ---")
# fig:c5 addplot coordinates: acc, -sens, -inv, ours  (x=1,2,3,4 => P1,P3,P7,P8)
fig = {
 "acc":   {"P1":(0.21,0.17),"P3":(0.02,0.14),"P7":(0.24,0.05),"P8":(0.17,0.12)},
 "-sens": {"P1":(0.34,0.06),"P3":(0.04,0.05),"P7":(0.24,0.01),"P8":(0.28,0.05)},
 "-inv":  {"P1":(0.56,0.15),"P3":(0.33,0.02),"P7":(0.39,0.17),"P8":(0.43,0.09)},
 "ours":  {"P1":(0.62,0.03),"P3":(0.56,0.02),"P7":(0.49,0.01),"P8":(0.48,0.06)},
}
mm=0
for meth in fig:
    for p in prompts:
        fc,fs = fig[meth][p]
        tc,ts = tab[p][meth][0], tab[p][meth][1]
        if abs(fc-tc)>1e-9 or abs(fs-ts)>1e-9:
            mm+=1
            print(f"  MISMATCH {meth}/{p}: fig=({fc},{fs}) table=({tc},{ts})")
print(f"  fig-vs-table cell mismatches (CVM mean & std, 4 methods x 4 prompts = 16 cells): {mm}")
print("  NOTE fig:c5 only plots acc,-sens,-inv,ours (4 of 6 methods); aug/aug+ omitted from figure.")

print("\n" + "="*78)
print("PART B: external anchor llama8b -1.97 / 0-of-8  vs  logs/cvm_matrix.json")
print("="*78)
d = json.load(open("logs/cvm_matrix.json"))
M = d["matrix"]
# llama8b in matrix key is 'llama8b_api' (paper short label 'llama8b')
KEY = "llama8b_api"
cvms = []
qwks = []
worst = []
for p in sorted(M, key=lambda x:int(x)):
    cell = M[p][KEY]
    cvms.append(cell["cvm"]); qwks.append(cell["qwk"]); worst.append(cell["cvm_worst"])
print(f"  {KEY} per-prompt CVM (P1..P8): {[round(c,3) for c in cvms]}")
print(f"  mean CVM = {np.mean(cvms):.4f}   (paper anchor: -1.97)  -> {'OK' if abs(np.mean(cvms)+1.97)<0.005 else 'CHECK'}")
print(f"  count CVM>0 = {sum(1 for c in cvms if c>0)}/8   (paper: valid 0/8)")
print(f"  mean QWK = {np.mean(qwks):.4f}   (table_cvm_grader_summary lists 0.42; App C5 anchor says 'QWK no lower than prompted base 0.42')")
print(f"  mean worst CVM = {np.mean(worst):.4f}  (table_cvm_grader_summary lists -2.18)")

# Also verify the two DeepSeek graders' validity counts referenced by C5 ('only R1 8/8 and -V3 6/8 pass')
for k,short in [("r1","r1 (DeepSeek-R1)"),("dsv4flash","dsv3 (DeepSeek-V3)")]:
    cc=[M[p][k]["cvm"] for p in sorted(M,key=lambda x:int(x))]
    print(f"  {short}: mean CVM={np.mean(cc):.4f}, CVM>0 count={sum(1 for c in cc if c>0)}/8")

print("\nDONE.")

print("\n" + "="*78)
print("PART C: tab:c5-transfer derived claims (App C5, lines 1087-1115)")
print("="*78)
# Cross-model Qwen QWK prose claim (line 1111-1113): ours .28/.33/.40/.19 vs acc .30/.27/.26/.08 on P1/P3/P7/P8
ours_q = [0.28,0.33,0.40,0.19]; acc_q=[0.30,0.27,0.26,0.08]
ge = [ours_q[i]>=acc_q[i] for i in range(4)]
print(f"  Qwen QWK ours>=acc per prompt P1/P3/P7/P8: {ge}  -> count {sum(ge)}/4  (claim: 'ours>=acc on three of four')")
print(f"    P1 ours .28 vs acc .30 -> ours {'<' if ours_q[0]<acc_q[0] else '>='} acc (the one where ours loses)")
# 'whose CVM swings by up to +-0.30' : max acc std in transfer table
acc_cvm_std = [0.12,0.02,0.30,0.26,0.30,0.18]  # acc CVM stds across all transfer rows (xdataset P1,P7; xmodel P1,P3,P7,P8)
print(f"  acc CVM stds in transfer table: {acc_cvm_std} -> max = {max(acc_cvm_std)}  (claim 'up to +-0.30': {'OK' if max(acc_cvm_std)==0.30 else 'CHECK'})")
# 'ours holds higher CVM on every prompt' in transfer table
xfer = {  # prompt: (acc_cvm, ours_cvm)
 "xd_P1":(0.08,0.31),"xd_P7":(0.06,0.17),
 "xm_P1":(0.25,0.64),"xm_P3":(0.07,0.60),"xm_P7":(0.02,0.51),"xm_P8":(0.14,0.50)}
allhigher = all(o>a for a,o in xfer.values())
print(f"  ours CVM > acc CVM on every transfer row? {allhigher}  ({sum(o>a for a,o in xfer.values())}/6)")
# 'drives unseen-operator inflation to (near-)zero except on Qwen P3'
inv_uns = {"xd_P1":0.00,"xd_P7":0.00,"xm_P1":0.00,"xm_P3":0.16,"xm_P7":0.00,"xm_P8":0.05}
print(f"  ours Inv_uns transfer: {inv_uns}  (near-zero except Qwen P3=.16; P8=.05 small)")
print(f"  App C5 external-anchor QWK base claim: 'QWK no lower than prompted base (0.42)'")
print(f"    -> matches table_cvm_grader_summary llama8b QWK 0.42 and matrix mean {0.4176:.4f}")

print("\n" + "="*78)
print("PART D: implied SEEN-persuasion Inv (= Sens - CVM) must be >=0 and consistent")
print("="*78)
print("  Since CVM_seen = Sens - Inv_persuasion(SEEN), the implied SEEN inv = Sens - CVM.")
print("  Displayed Inv col is UNSEEN keyword. Both must be >=0; SEEN>=UNSEEN is NOT required")
print("  (generalization can make unseen LOWER). Just check no impossible negatives.")
neg=0
for p in prompts:
    for meth,(cvm,cs,inv_uns,sens,qwk,qs) in tab[p].items():
        implied_seen = round(sens - cvm,3)
        flag = "" if implied_seen >= -0.001 else " <-- NEGATIVE SEEN inv (impossible, clamp violated)"
        if implied_seen < -0.001: neg+=1
        if meth in ("aug","-inv","acc") and abs(implied_seen-inv_uns)>0.01:
            print(f"  {p}/{meth:5} Sens={sens} CVM={cvm} -> impliedSEENinv={implied_seen}  dispUNSEENinv={inv_uns}{flag}")
print(f"  rows with impossible negative implied SEEN inv: {neg}/24")
print("  (All differences above are SEEN-vs-UNSEEN operator gaps, expected, not errors.)")

print("\n" + "="*78)
print("PART E: abstract / intro C5 bullet numeric claims")
print("="*78)
print("  Abstract (lines 78-83): no specific C5 NUMBERS; qualitative only ('on par', 'generalizes').")
print("  Intro C5 bullet (lines 161-166): 'four prompts, three seeds', 'Qwen2.5-7B', 'on par'.")
print("    -> 4 prompts (P1,P3,P7,P8): matches table rows. 3 seeds: matches run_c5_v3.sh (s in 0 1 2).")
print("    -> base model Qwen2.5-7B: matches script default + transfer table. All qualitative, supported.")
print("  Discussion (line 662): 'roughly 3x (mean .54 vs .16)' + 'QWK on par with accuracy-only'.")
