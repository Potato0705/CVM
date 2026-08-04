#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Format a pilot CSV (sheet/key) into an annotation-friendly .xlsx (wrapped essay column,
highlighted score column to fill, frozen header). Local; needs openpyxl.
Usage:  python scripts/analysis/format_pilot_xlsx.py human_pilot 8
"""
import sys, csv, openpyxl
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter

HP, P = sys.argv[1], sys.argv[2]


def to_xlsx(csv_path, xlsx_path, essay_col=None, score_col=None):
    rows = list(csv.reader(open(csv_path, encoding="utf-8")))
    wb = openpyxl.Workbook(); ws = wb.active
    for r in rows:
        ws.append(r)
    for c in ws[1]:
        c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="D9E1F2")
    ws.column_dimensions["A"].width = 8
    if essay_col is not None:
        ws.column_dimensions[get_column_letter(essay_col + 1)].width = 95
    if score_col is not None:
        ws.column_dimensions[get_column_letter(score_col + 1)].width = 16
    for row in ws.iter_rows(min_row=2):
        if essay_col is not None and len(row) > essay_col:
            row[essay_col].alignment = Alignment(wrap_text=True, vertical="top")
        if score_col is not None and len(row) > score_col:
            row[score_col].fill = PatternFill("solid", fgColor="FFF2CC")
    ws.freeze_panes = "A2"
    wb.save(xlsx_path)


to_xlsx(f"{HP}/pilot_p{P}_sheet.csv", f"{HP}/pilot_p{P}_sheet.xlsx", essay_col=1, score_col=2)
to_xlsx(f"{HP}/pilot_p{P}_KEY.csv", f"{HP}/pilot_p{P}_KEY.xlsx")
print(f"formatted human_pilot/pilot_p{P}_sheet.xlsx and pilot_p{P}_KEY.xlsx")
