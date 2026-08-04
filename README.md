# Edu / WISE-AES

This repository contains the WISE-AES research codebase for LLM-based automated essay scoring (AES). The current locked mainline is:

```text
APRC-OAG: Anchor Protocol Risk-Certified Ordinal Graph
```

The project studies a specific protocol-learning question:

```text
If anchors are useful for LLM essay scoring, which limited-budget anchor protocol should be trusted?
```

The final scoring model is a fixed local LLM. We do not train a final scorer, do not perform test-time calibration, and do not use hidden evidence at test time. All method logic is restricted to validation-time anchor protocol generation and risk-certified protocol selection.

## Research Boundary

An essay scoring protocol is:

```text
P = (I, A)

I: fixed scoring instruction / rubric
A: anchor bank
M: fixed local LLM
```

For a test essay `x`, the final prediction is always:

```text
y_hat = M(x | P*)
```

where `P*` is selected using validation-only evidence. Test labels are never used to select anchors, tune thresholds, modify prompts, or choose protocols.

Strict constraints:

- No trained final scorer.
- No test-time calibration.
- No test-time hidden evidence.
- No test-guided parser, threshold, anchor, or prompt changes.
- `final_pace_calibrated=false` for the current paper mainline.
- Final test metrics are raw LLM scores under the selected protocol.

## Current Main Method: APRC-OAG

APRC-OAG separates candidate generation from protocol certification.

### Candidate Protocol Generation

Candidate protocols share the same fixed instruction `I` but use different anchor banks `A_j`:

1. `no_anchor`
2. `static_k_anchor`
3. `scale_ladder_k_anchor`
4. `retrieval_k_anchor`
5. `ordinal_anchor_graph_k_anchor` / OAG weighted-local anchors
6. OAG retrieval-grounded anchors

Optional ablation families such as scale-grounded static or retrieval anchors are treated as diagnostics, not as new main methods.

### Ordinal Anchor Graph

OAG represents the score scale as adjacent ordinal nodes and estimates boundary unreliability on `V_diag`.

The graph records:

- score nodes and adjacent score boundaries;
- local boundary error;
- high-tail and max-score under-scoring;
- bootstrap instability;
- budget allocation by boundary;
- selected lower/upper boundary-grounding anchors.

OAG is used only to generate candidate anchor protocols. It is not a final scorer.

### APRC Risk Certificate

Each candidate protocol is scored on `V_diag` and `V_sel` with the same fixed LLM. APRC selects a protocol using a validation-only risk certificate instead of directly maximizing `V_sel` QWK.

Certificate metrics include:

- `V_sel` QWK;
- `V_diag / V_sel` consistency gap;
- bootstrap lower bound;
- MAE;
- score compression index, `std(pred) / std(gold)`;
- range coverage;
- prediction--gold score TV distance;
- high-score recall;
- max-score recall;
- token cost.

Reject reasons are written into the run outputs, including:

- `diag_sel_qwk_gap`
- `bootstrap_lower_too_low`
- `scale_range_coverage`
- `score_compression`
- `mae_degradation`
- `score_tv_high`
- `token_over_budget`

The highest-`V_sel` candidate may be rejected if its validation-side risk signature is unsafe.

## Data Split Semantics

The runner separates validation evidence into diagnostic and selection portions.

```text
train / anchor pool:
  candidate anchor source only

V_diag:
  boundary diagnostics, OAG budget allocation, diagnostic consistency

V_sel:
  protocol selection and risk certificate only

test:
  final raw-score evaluation and post-hoc replay analysis only
```

Replay scripts may compute post-hoc test regret for analysis, but these results must not change selected protocols or thresholds.

## Important Files

Core runner:

- `scripts/run_anchor_budget_experiment.py`

APRC-OAG:

- `scripts/ordinal_anchor_graph.py`
- `scripts/analysis/score_oag_rc_candidates_posthoc.py`
- `scripts/posthoc_score_missing_candidates.py`

APRC analysis:

- `scripts/aprc_analysis_common.py`
- `scripts/analyze_aprc_readiness.py`
- `scripts/analyze_aprc_bootstrap_replay.py`
- `scripts/analyze_aprc_certificate_margins.py`
- `scripts/analyze_aprc_ablation_readiness.py`
- `scripts/analyze_oag_candidate_distinction.py`
- `scripts/analyze_oag_boundary_chain.py`
- `scripts/analysis/analyze_aprc_oag_replay.py`
- `scripts/analysis/analyze_aprc_adaptive_budget.py`

Historical diagnostic modules retained for ablation and audit:

- `scripts/bapr_repair.py`
- `scripts/anchor_stability.py`
- `scripts/analyze_bapr_same_split_attribution.py`
- `scripts/analyze_bapr_parent_sensitivity.py`

Paper sources and manuscript figures are kept outside this repository.

## Formal Experiment Configs

Formal APRC-OAG configs are under:

```text
configs/formal_aprc_oag/
configs/formal_aprc_oag_fullfold/
```

Focused ablation and rescue configs include:

```text
configs/anchor_budget_aprc_ablation_p1_seed42.yaml
configs/anchor_budget_aprc_ablation_p1_seed43.yaml
configs/anchor_budget_aprc_ablation_p2_seed42.yaml
configs/anchor_budget_aprc_ablation_p2_seed43.yaml
configs/anchor_budget_aprc_ablation_p7_seed42.yaml
configs/anchor_budget_aprc_ablation_p7_seed43.yaml
configs/anchor_budget_aprc_p1_seed43_budget_rescue.yaml
```

## Running Experiments

Example single run:

```bash
python scripts/run_anchor_budget_experiment.py \
  --config configs/formal_aprc_oag_fullfold/anchor_budget_aprc_oag_fullfold_p1_fold0_seed101.yaml \
  --fold 0 \
  --methods ordinal_anchor_graph_rc_k_anchor \
  --ks 9 \
  --output-root logs/anchor_budget_fullfold_aprc_oag
```

Fake-scoring smoke path:

```bash
python scripts/run_anchor_budget_experiment.py \
  --config configs/anchor_budget_bapr_v1.yaml \
  --fold 0 \
  --methods ordinal_anchor_graph_rc_k_anchor \
  --ks 9 \
  --fake-scoring \
  --output-root logs/oag_rc_fake_smoke \
  --no-resume-existing
```

The fake path is for runner, split, output, and resume validation only. It does not validate real model quality.

## Expected Run Outputs

Standard anchor run outputs:

```text
anchor_bank.json
anchor_metrics.json
anchor_selection_trace.jsonl
predictions.csv
prediction_distribution.csv
score_boundary_metrics.json
summary.md
```

OAG / APRC outputs:

```text
ordinal_anchor_graph.json
boundary_unreliability.csv
boundary_budget_allocation.csv
oag_anchor_selection_trace.jsonl
oag_candidate_banks.jsonl
oag_risk_control_selection.csv
oag_protocol.txt
run_summary.json
```

Post-hoc replay outputs may include:

```text
posthoc_candidate_test/oag_rc_candidate_posthoc_test.csv
aprc_naive_vs_certified_replay.csv
aprc_without_vs_with_oag.csv
aprc_scale_guard_ablation.csv
oag_candidate_family_comparison.csv
```

## Paper Tables

The current paper uses four core result blocks:

1. Main raw-score performance across ASAP P1--P8.
2. Scale-grounding and boundary metrics.
3. APRC replay: naive `V_sel` selection vs risk-certified selection.
4. OAG ablation: random/uniform boundary allocation vs OAG boundary allocation.

Table sources are kept with the manuscript, outside this repository.

## Tests

Run all tests:

```bash
pytest -q
```

Run APRC/OAG-focused tests:

```bash
pytest tests/test_ordinal_anchor_graph.py tests/test_oag_rc_analysis.py tests/test_anchor_budget.py -q
```

Run historical anchor-stability and BAPR tests:

```bash
pytest tests/test_bapr_repair.py -q
```

Unit tests use toy data or fake scoring and must not call the real LLM.

## Development Policy

The APRC-OAG mainline is frozen for paper experiments. Do not add new method families during formal evaluation.

Allowed during paper-stage work:

- bug fixes;
- deterministic sorting and resume fixes;
- output completeness fixes;
- split-hash checks;
- replay and table-generation scripts;
- paper text and figure updates.

Not allowed without an explicit research reset:

- new candidate family;
- repair operator changes;
- hidden-evidence mainline;
- contrastive-anchor old logic;
- instruction evolution;
- trained scorer;
- test-time calibration;
- threshold tuning using test results.

## Current Interpretation

Current results should be framed carefully. APRC-OAG is best described as a risk-certified protocol-selection framework for fixed-LLM essay scoring. Replay evidence shows that APRC can reduce unsafe validation selections, while OAG candidates provide auditable boundary-risk alternatives. Aggregate QWK gains are not uniformly positive, so the paper should avoid claiming that OAG always dominates retrieval or static anchors.
