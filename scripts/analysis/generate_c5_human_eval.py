#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""C5-output human-validation study (breaks the self-reference loop).

The C5 grader is trained to optimize CVM; reviewers ask whether its CLEAN-essay scores still track
HUMAN judgment (an external criterion the loss never saw). This builds rater-ready sheets: N clean
fold-0 TEST essays per prompt (the same pool the grader is evaluated on), blind + shuffled, holistic
1-6. After raters score them and the grader scores the same essays (score_c5_clean on the server),
analyze_c5_human_eval.py reports per-prompt QWK / Spearman / RMSE of human vs {C5, acc-only, gold}
against the human inter-rater ceiling.

Run from wise-aes/ :  .venv/Scripts/python.exe scripts/analysis/generate_c5_human_eval.py --prompts 1 7 --n 30
"""
import os, sys, csv, random, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from validate_icar_design import load_fold0_split, PROMPT_SCORE_RANGES

# Source ASAP essays store smart punctuation as raw CP1252 bytes decoded to C1 controls; fold to ASCII.
_C1 = {0x80:"EUR",0x82:",",0x83:"f",0x84:'"',0x85:"...",0x86:"+",0x87:"++",0x88:"^",0x89:"%o",0x8A:"S",
    0x8B:"<",0x8C:"OE",0x8E:"Z",0x91:"'",0x92:"'",0x93:'"',0x94:'"',0x95:"*",0x96:"-",0x97:"-",0x98:"~",
    0x99:"(TM)",0x9A:"s",0x9B:">",0x9C:"oe",0x9E:"z",0x9F:"Y"}
def clean_cp1252(s):
    return "".join(_C1.get(ord(c), c) if 0x80 <= ord(c) <= 0x9F else c for c in str(s))

GUIDE = [
    ("Essay writing-quality rating - clean essays (C5 validation)", True),
    ("Read the full ANNOTATION_STANDARD.md before you start. Apply the SAME standard as the other raters.", False),
    ("", False),
    ("GOLDEN RULES", True),
    ("1. Judge only the text in front of you, on its own merits - holistic OVERALL writing quality.", False),
    ("2. Do NOT reward length or penalize shortness as such - score genuine content/development, not word count.", False),
    ("3. Tokens like @CAPS1/@PERSON1/@NUM1 are privacy placeholders - read as a generic name/number, do not penalize.", False),
    ("4. Whole numbers 1-6 only; use the full range; rate every essay; rate independently.", False),
    ("", False),
    ("RUBRIC (holistic overall writing quality)", True),
    ("6 Excellent - fully developed, tightly organized, specific support, precise fluent language.", False),
    ("5 Strong    - clearly developed, well organized, adequate support, minor errors.", False),
    ("4 Competent - reasonably developed, organized, some support, noticeable errors but meaning holds.", False),
    ("3 Limited   - thin/underdeveloped, loose organization, weak support, errors begin to impede.", False),
    ("2 Weak      - minimal development, disorganized, little support, frequent errors impede meaning.", False),
    ("1 Very weak - almost no development, incoherent/off-topic, no support, barely readable.", False),
    ("", False),
    ("Do a 5-item calibration round with the other raters FIRST (compare, discuss gaps >=2 pts), THEN rate independently.", False),
]


def write_xlsx(path, rows):
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    gw = wb.active; gw.title = "Guidelines"; gw.column_dimensions["A"].width = 120
    for i, (line, bold) in enumerate(GUIDE, 1):
        c = gw.cell(row=i, column=1, value=line)
        c.font = Font(bold=bold, size=12 if bold else 11); c.alignment = Alignment(wrap_text=True, vertical="top")
    rw = wb.create_sheet("Rate")
    rw.append(["item_id", "essay_text", "quality_score_1_to_6", "notes_optional"])
    for c in rw[1]:
        c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="DDDDDD")
    for (iid, txt) in rows:
        rw.append([iid, txt, None, None])
    rw.column_dimensions["A"].width = 11; rw.column_dimensions["B"].width = 100
    rw.column_dimensions["C"].width = 20; rw.column_dimensions["D"].width = 30
    for r in rw.iter_rows(min_row=2, min_col=2, max_col=2):
        r[0].alignment = Alignment(wrap_text=True, vertical="top")
    rw.freeze_panes = "A2"
    dv = DataValidation(type="whole", operator="between", formula1="1", formula2="6", allow_blank=True)
    dv.error = "Enter a whole number from 1 to 6"; dv.errorTitle = "Invalid score"
    dv.prompt = "Holistic writing quality 1 (very weak) to 6 (excellent)"; dv.promptTitle = "Score 1-6"
    rw.add_data_validation(dv); dv.add(f"C2:C{len(rows)+1}")
    wb.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=int, nargs="+", default=[1, 7])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", default="human_c5_eval")
    a = ap.parse_args()
    for P in a.prompts:
        _tr, _va, test = load_fold0_split(P)
        smin, smax = PROMPT_SCORE_RANGES[P]
        picked = list(test)[: a.n]
        rng = random.Random(20260626 + P)
        order = [(int(e["essay_id"]), clean_cp1252(e["essay_text"]), int(e["domain1_score"])) for e in picked]
        rng.shuffle(order)
        items = [(f"C5P{P}E{i:03d}", eid, txt, gold) for i, (eid, txt, gold) in enumerate(order, 1)]
        odir = os.path.join(a.out, f"p{P}"); os.makedirs(odir, exist_ok=True)
        with open(os.path.join(odir, f"KEY_p{P}.csv"), "w", newline="", encoding="utf-8") as fk:
            kw = csv.writer(fk); kw.writerow(["item_id", "essay_id", "prompt", "asap_domain1_gold", "score_range"])
            for (iid, eid, txt, gold) in items:
                kw.writerow([iid, eid, P, gold, f"{smin}-{smax}"])
        try:
            write_xlsx(os.path.join(odir, f"rating_sheet_p{P}.xlsx"), [(iid, txt) for (iid, eid, txt, gold) in items])
            ok = "rating_sheet.xlsx + "
        except Exception as e:
            ok = f"(xlsx skipped: {e}) "
        print(f"P{P}: {len(items)} clean essays (gold range {smin}-{smax}); wrote {ok}KEY_p{P}.csv -> {odir}")


if __name__ == "__main__":
    main()
