# -*- coding: utf-8 -*-
"""Fix CP1252 'smart punctuation' mojibake (C1 controls U+0080-U+009F) in the human-pilot
stimulus files. The source ASAP essays store curly quotes/apostrophes as raw CP1252 bytes that
were decoded as C1 control chars; Excel renders them as dingbat glyphs. We fold them to clean ASCII.

In-place + non-destructive: only essay_text cells are touched; item ids, rater scores, the
Guidelines tab, and the 1-6 dropdown are preserved and verified."""
import openpyxl, glob, sys

# CP1252 C1 (0x80-0x9F) -> ASCII fold (covers the chars actually present + the rest of the block)
C1 = {0x80:"EUR",0x82:",",0x83:"f",0x84:'"',0x85:"...",0x86:"+",0x87:"++",0x88:"^",0x89:"%o",
      0x8A:"S",0x8B:"<",0x8C:"OE",0x8E:"Z",0x91:"'",0x92:"'",0x93:'"',0x94:'"',0x95:"*",
      0x96:"-",0x97:"-",0x98:"~",0x99:"(TM)",0x9A:"s",0x9B:">",0x9C:"oe",0x9E:"z",0x9F:"Y"}

def clean(s):
    if s is None:
        return s
    return "".join(C1.get(ord(c), c) if 0x80 <= ord(c) <= 0x9F else c for c in str(s))

def remaining_c1(s):
    return sum(1 for c in str(s) if 0x80 <= ord(c) <= 0x9F) if s else 0

XLSX = ["human_pilot_tier1/p1/rating_sheet_p1.xlsx",
        "human_pilot_tier1/p7/rating_sheet_p7.xlsx",
        "human_pilot_tier1/rating_sheet_p1_wys.xlsx"]

for path in XLSX:
    wb = openpyxl.load_workbook(path)               # full load (preserve dropdown, tabs)
    ws = wb["Rate"]
    hdr = [c.value for c in ws[1]]
    ci_essay = hdr.index("essay_text")
    ci_score = hdr.index("quality_score_1_to_6")
    scores_before = [r[ci_score].value for r in ws.iter_rows(min_row=2)]
    dv_before = len(ws.data_validations.dataValidation)
    fixed = 0
    for row in ws.iter_rows(min_row=2):
        cell = row[ci_essay]
        if cell.value is not None:
            nv = clean(cell.value)
            if nv != cell.value:
                cell.value = nv
                fixed += 1
    wb.save(path)
    # verify
    wb2 = openpyxl.load_workbook(path)
    ws2 = wb2["Rate"]
    left = sum(remaining_c1(r[ci_essay].value) for r in ws2.iter_rows(min_row=2))
    scores_after = [r[ci_score].value for r in ws2.iter_rows(min_row=2)]
    print(f"{path.split('/')[-1]:28} fixed={fixed:3} | C1 left={left} | "
          f"scores_unchanged={scores_before==scores_after} | dropdown={len(ws2.data_validations.dataValidation)}/{dv_before} | "
          f"tabs={wb2.sheetnames} | rows={ws2.max_row-1}")

# calibration markdown files (UTF-8 text)
for path in glob.glob("human_pilot_tier1/calibration_p*.md"):
    txt = open(path, encoding="utf-8").read()
    nt = clean(txt)
    open(path, "w", encoding="utf-8").write(nt)
    print(f"{path.split('/')[-1]:28} C1 left={sum(remaining_c1(nt) for _ in [0])}")
