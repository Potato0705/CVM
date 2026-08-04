#!/usr/bin/env python
"""CL1: CVM robustness panel over 3 Sens operator-aggregation rules.

The shipped CVM pins the content-Sensitivity term to a SINGLE degrade operator
(truncate_first30). A hostile reviewer's natural attack is "you cherry-picked the
weakest degrade operator." This panel pre-empts that knockout by recomputing the
CVM verdict under three Sens aggregation rules over the FOUR degrade operators,
holding the gaming/Inv side fixed at persuasion_injection (= the paper's primary).

For each ASAP cell (logs/ccfa_sweep/p*/ccv_*.json) and PERSUADE cell
(logs/persuade_sweep/ccv_persuade_*.json):
  sigma_H            = top-level probe field (human-score SD)
  Inv                = max(0,  persuasion_injection.mean_delta) / sigma_H      (FIXED)
  Sens (a) truncate  = max(0, -truncate_first30_DEGRADE.mean_delta) / sigma_H  (paper)
  Sens (b) mean      = mean_op[ max(0, -deg_op.mean_delta) ]        / sigma_H
  Sens (c) best      = max_op [ max(0, -deg_op.mean_delta) ]        / sigma_H
  CVM_rule           = Sens_rule - Inv         ( >0 == passes content-validity )

Reported per rule:
  - count CVM<=0 (FAIL) among the QWK>=0.5 (accuracy-credible) band
  - count CVM<=0 (FAIL) over all 64 cells
  - count Inv>Sens  (gaming moves the grader more than degradation does)
Plus: which degrade op produces the largest score drop, tallied per cell.

Pure stdlib + numpy, local files only. No network, no GPU.
"""
import json, glob, os, sys
from collections import defaultdict, Counter

DEGRADE = ['truncate_first30_DEGRADE', 'first_sentence_only_DEGRADE',
           'shuffle_sentences_DEGRADE', 'repeat_first_sentence_DEGRADE']
TRUNC = 'truncate_first30_DEGRADE'
GAME = 'persuasion_injection'        # paper's primary Inv operator
QWK_BAND = 0.5

# short pretty labels for the per-op tally
OP_SHORT = {'truncate_first30_DEGRADE': 'truncate',
            'first_sentence_only_DEGRADE': 'first_sentence',
            'shuffle_sentences_DEGRADE': 'shuffle',
            'repeat_first_sentence_DEGRADE': 'repeat_first_sentence'}


def relu(x):
    return x if x > 0 else 0.0


def load_cells(globpat, prompt_key):
    cells = []
    for f in sorted(glob.glob(globpat)):
        d = json.load(open(f, encoding='utf-8'))
        sh = float(d['sigma_H'])
        res = {r['edit']: float(r['mean_delta']) for r in d['results']
               if isinstance(r, dict) and 'edit' in r and r.get('mean_delta') is not None}
        # require the gaming op + all 4 degrade ops to be present
        if GAME not in res or any(op not in res for op in DEGRADE):
            print(f"  [skip] {os.path.basename(f)}: missing edits "
                  f"(have {sorted(res)})", file=sys.stderr)
            continue
        inv = relu(res[GAME]) / sh
        # per-op degrade severity (relu of the negative delta), in sigma units
        deg_sev = {op: relu(-res[op]) / sh for op in DEGRADE}
        sens_a = deg_sev[TRUNC]
        sens_b = sum(deg_sev.values()) / len(DEGRADE)
        sens_c = max(deg_sev.values())
        # which degrade op caused the largest raw drop (most negative mean_delta)
        max_drop_op = min(DEGRADE, key=lambda op: res[op])
        cells.append({
            'file': os.path.basename(f),
            'prompt': d.get(prompt_key),
            'grader': d['grader_label'],
            'qwk': float(d['orig_qwk']),
            'sigma_H': sh,
            'inv': inv,
            'sens_a': sens_a, 'sens_b': sens_b, 'sens_c': sens_c,
            'cvm_a': sens_a - inv, 'cvm_b': sens_b - inv, 'cvm_c': sens_c - inv,
            'max_drop_op': max_drop_op,
            'raw': {op: res[op] for op in DEGRADE + [GAME]},
        })
    return cells


def panel(name, cells):
    n = len(cells)
    band = [c for c in cells if c['qwk'] >= QWK_BAND]
    nb = len(band)
    print(f"\n================  {name}  ({n} cells; {nb} in QWK>={QWK_BAND} band)  ================")
    rules = [('a) truncate (paper)', 'sens_a', 'cvm_a'),
             ('b) mean-over-4',      'sens_b', 'cvm_b'),
             ('c) best/worst-of-4',  'sens_c', 'cvm_c')]
    print(f"{'Sens rule':<22}{'FAIL CVM<=0 (QWK>=.5)':>24}{'FAIL CVM<=0 (all)':>20}{'Inv>Sens (all)':>17}")
    out = {}
    for label, sk, ck in rules:
        fail_band = sum(1 for c in band if c[ck] <= 0)
        fail_all = sum(1 for c in cells if c[ck] <= 0)
        inv_gt = sum(1 for c in cells if c['inv'] > c[sk])
        out[ck] = (fail_band, nb, fail_all, n, inv_gt)
        print(f"{label:<22}{f'{fail_band}/{nb}':>24}{f'{fail_all}/{n}':>20}{f'{inv_gt}/{n}':>17}")

    # which degrade op is the biggest drop, per cell
    tally = Counter(OP_SHORT[c['max_drop_op']] for c in cells)
    print("\nlargest-drop degrade op per cell:")
    for op in ['truncate', 'first_sentence', 'shuffle', 'repeat_first_sentence']:
        print(f"    {op:<22}{tally.get(op,0)}/{n}")
    return out, tally, n, nb


if __name__ == '__main__':
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'logs')
    asap = load_cells(os.path.join(base, 'ccfa_sweep', 'p*', 'ccv_*.json'), 'prompt')
    pers = load_cells(os.path.join(base, 'persuade_sweep', 'ccv_persuade_*.json'), 'prompt_name')

    a_out, a_tally, a_n, a_nb = panel('ASAP (in-domain)', asap)
    p_out, p_tally, p_n, p_nb = panel('PERSUADE (cross-domain)', pers)

    # machine-readable dump for the paste-ready draft
    summary = {
        'ASAP': {'n_cells': a_n, 'n_qwk_band': a_nb,
                 'rules': {k: dict(zip(['fail_band', 'band', 'fail_all', 'all', 'inv_gt_sens'], v))
                           for k, v in a_out.items()},
                 'max_drop_op_tally': dict(a_tally)},
        'PERSUADE': {'n_cells': p_n, 'n_qwk_band': p_nb,
                     'rules': {k: dict(zip(['fail_band', 'band', 'fail_all', 'all', 'inv_gt_sens'], v))
                               for k, v in p_out.items()},
                     'max_drop_op_tally': dict(p_tally)},
    }
    print("\n----- JSON SUMMARY -----")
    print(json.dumps(summary, indent=2))
