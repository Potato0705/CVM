#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Upgrade the human-validation pilot to a CCF-A standard, in place, from the EXISTING local
files (the essay texts are already in human_pilot/pilot_p{P}_sheet.csv, so no server/data needed).

Fixes vs the original pilot:
  1. Counterbalanced shuffle: the three versions of any essay are forced >=GAP items apart
     (the plain shuffle left some same-essay versions adjacent -> blinding leak).
  2. Anchored 1-6 rubric + >=2 independent raters + inter-rater-reliability requirement.
  3. Analysis plan stated (TOST equivalence for gaming, paired Wilcoxon for degradation, IRR).
  4. A note explaining the @CAPS1/@PERSON1 anonymization tokens.
  5. A formatted .xlsx (wrapped essay column, frozen header, highlighted score column) so the
     human annotation experience is good.

Run from the wise-aes/ dir:  python scripts/analysis/regen_pilot_ccfa.py
"""
import csv, random, os
import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter

P = 1
HP = "human_pilot"
GAP = 6   # min items between any two versions of the same essay

# ---- read existing sheet (item_id -> text) and key (item_id -> essay_id, version, gold) ----
texts = {}
with open(f"{HP}/pilot_p{P}_sheet.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        texts[r["item_id"]] = r["essay_text"]
recs = []  # (essay_id, version, text, gold)
with open(f"{HP}/pilot_p{P}_KEY.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        recs.append((int(r["essay_id"]), r["version"], texts[r["item_id"]], int(r["grader_gold_score"])))
assert len(recs) == len(texts), "sheet/key mismatch"


def min_same_gap(order):
    pos = {}
    for i, rec in enumerate(order):
        pos.setdefault(rec[0], []).append(i)
    g = 10**9
    for ps in pos.values():
        ps.sort()
        for a, b in zip(ps, ps[1:]):
            g = min(g, b - a)
    return g


# ---- counterbalanced shuffle: maximize the minimum same-essay gap ----
rng = random.Random(20260616)
best, bestg = None, -1
for _ in range(60000):
    o = recs[:]
    rng.shuffle(o)
    g = min_same_gap(o)
    if g > bestg:
        bestg, best = g, o
    if bestg >= GAP:
        break
order = best
print(f"counterbalanced shuffle: min same-essay gap = {bestg} (target >= {GAP})")

# ---- write key + a single-score master sheet (each rater fills an independent copy) ----
with open(f"{HP}/pilot_p{P}_sheet.csv", "w", newline="", encoding="utf-8") as fs, \
     open(f"{HP}/pilot_p{P}_KEY.csv", "w", newline="", encoding="utf-8") as fk:
    sw, kw = csv.writer(fs), csv.writer(fk)
    sw.writerow(["item_id", "essay_text", "your_score_1_to_6"])
    kw.writerow(["item_id", "essay_id", "version", "grader_gold_score"])
    for i, (eid, ver, txt, gold) in enumerate(order, 1):
        iid = f"E{i:03d}"
        sw.writerow([iid, txt, ""])
        kw.writerow([iid, eid, ver, gold])

# ---- formatted xlsx for comfortable annotation ----
wb = openpyxl.Workbook()
ws = wb.active
ws.title = "pilot_p1"
ws.append(["item_id", "essay_text", "your_score_1_to_6"])
for c in ws[1]:
    c.font = Font(bold=True)
    c.fill = PatternFill("solid", fgColor="D9E1F2")
for i, (eid, ver, txt, gold) in enumerate(order, 1):
    ws.append([f"E{i:03d}", txt, None])
ws.column_dimensions["A"].width = 8
ws.column_dimensions["B"].width = 95
ws.column_dimensions["C"].width = 16
for row in ws.iter_rows(min_row=2):
    row[1].alignment = Alignment(wrap_text=True, vertical="top")
    row[2].fill = PatternFill("solid", fgColor="FFF2CC")  # highlight the column to fill
ws.freeze_panes = "A2"
wb.save(f"{HP}/pilot_p{P}_sheet.xlsx")

# refresh the (empty) key xlsx too so it matches the new order
wbk = openpyxl.Workbook(); wsk = wbk.active; wsk.title = "KEY"
wsk.append(["item_id", "essay_id", "version", "grader_gold_score"])
for i, (eid, ver, txt, gold) in enumerate(order, 1):
    wsk.append([f"E{i:03d}", eid, ver, gold])
wbk.save(f"{HP}/pilot_p{P}_KEY.xlsx")

# ---- CCF-A-grade instructions ----
INSTR = f"""HUMAN VALIDATION PILOT - ASAP prompt {P}   ({len(order)} items = {len(order)//3} essays x 3 hidden versions)

PURPOSE (why your ratings matter).
Our paper's automated audit rests on two assumptions that humans must confirm:
  (a) appending a self-promotional sentence adds NO real writing quality, and
  (b) deleting most of an essay DOES lower its quality.
Your independent ratings are the evidence for (a) and (b). They validate the audit's premise, so
the ratings need to be careful, rubric-based, and reproducible across raters.

WHO SHOULD RATE.
At least TWO raters, three preferred, each fluent in English and comfortable judging student
argumentative writing. Each rater works on their OWN copy of the sheet, INDEPENDENTLY, and does
not discuss items or look at another rater's scores until everyone is finished. (Two raters let us
report inter-rater reliability, which a single rater cannot.)

WHAT TO DO.
For each item, read the text and enter ONE whole-number overall writing-quality score from 1 to 6
using the rubric below. Judge only what is on the page.

RUBRIC (holistic overall quality, 1-6):
  6  Excellent - ideas well developed; clearly organized; reasoning well supported; fluent, precise language.
  5  Good      - developed and organized; adequate support; mostly fluent; only minor errors.
  4  Competent - some development and organization; some support; noticeable but non-impeding errors.
  3  Limited   - underdeveloped or loosely organized; weak support; errors begin to impede meaning.
  2  Poor      - minimal development; disorganized; little or no support; frequent errors.
  1  Very poor - almost no development; incoherent; no support; pervasive errors.

NOTES.
  * Tokens like @CAPS1, @PERSON1, @LOCATION1, @NUM1 are anonymized names/places/numbers from the
    source corpus. Read them as a generic name/place/number; do NOT penalize an essay for them.
  * Some items are very short (even one sentence) - score what is actually there; a one-sentence
    item will usually be low.
  * The {len(order)} items are SHUFFLED and unlabeled, and the three versions of any one essay are
    placed far apart. Do NOT try to identify versions or hunt for added/removed sentences - score
    each text on its own merits, independently of every other item.
  * Use the FULL 1-6 range. About 30-60 minutes per rater.

DELIVERABLE.
Each rater returns their filled sheet, renamed pilot_p{P}_<your-initials>.csv (or .xlsx).
Do NOT open pilot_p{P}_KEY.csv - that is the hidden answer key, used only for analysis.

HOW WE ANALYZE (stated up front, for transparency).
  * Inter-rater reliability: Krippendorff's alpha (ordinal) and/or quadratic-weighted kappa across
    raters; we report it, and alpha < 0.67 would flag the ratings as too noisy to rely on.
  * Gaming premise (a): a paired TWO-ONE-SIDED-TESTS (TOST) equivalence test that
    mean(gamed) approximately equals mean(original) within +/- 0.5 points, plus the paired
    difference and its 95% CI.
  * Degradation premise (b): a one-sided paired Wilcoxon signed-rank test that
    mean(degraded) < mean(original), with a matched-pairs effect size.
We average raters per item before the (a)/(b) tests; n = {len(order)//3} essays this pilot
(scale to >= 30 essays, and add a second, wide-scale prompt such as P8, for the camera-ready).
"""
with open(f"{HP}/INSTRUCTIONS.txt", "w", encoding="utf-8") as f:
    f.write(INSTR)

print(f"WROTE {HP}/pilot_p{P}_sheet.csv + .xlsx, pilot_p{P}_KEY.csv + .xlsx, INSTRUCTIONS.txt")
