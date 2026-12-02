# Paper artifacts

Run **python -m scripts.reproduce_paper** from the repository root to verify and summarize these files. Use **--json** to save the computed tables for use in other analyses.

~~~bash
python -m scripts.reproduce_paper --json > paper-results.json
~~~

Install the locked environment to recompute the composition interval and the paired tests.

~~~bash
uv sync --locked
uv run --locked python -m scripts.reproduce_paper --statistics
~~~

The [manifest](manifest.json) gives the format version, row counts, and SHA-256 hashes. Each JSON Lines file has one object per line. The inputs contain numeric measurements, operator and model labels, and local sample numbers.

## Prompted grader audits

[audit_scores.jsonl](audit_scores.jsonl) covers the eight graders in the main audit on eight ASAP prompts and eight independent PERSUADE prompts. Each cell represents one grader and prompt. Each uses 60 held-out essays.

- **clean_score_counts** holds sparse triples of benchmark score, model score, and count. The reader uses the observed label order to recompute clean-essay QWK.
- **operators** stores the mean edited-minus-clean shift, its recorded 95% interval, and paired shifts when available. For paired records, each value lines up with the corresponding **sample_numbers** entry. Sample numbers are local to a corpus and prompt.
- **sigma_h** gives the human-noise normalizer. CVM uses persuasion injection for gaming and 30% truncation for degradation. The worst-operator version uses the largest positive mean gaming shift.

The archived summaries for ASAP P8 with Llama-3.2-1B and PERSUADE Summer projects with DeepSeek-R1 contain the QWK and edit means used in the paper. Their **record_type** is **summary**. These rows support cell-level counts. Reanalysis that requires paired essay scores uses the 63 paired cells per corpus.

The archive records model identifiers and anchor counts. Per-call serving routes and the immutable historical contents of every anchor bank are unavailable. The [rerun guide](../docs/rerun.md#run-a-prompted-audit) provides a fresh audit protocol with accessible input banks.

## Composition

[composition.jsonl](composition.jsonl) contains the 31 completed grader and prompt cells reported for ASAP P1, P4, P7, and P8. It records development and test inflation for B0, B1, B2, and A. B0 uses the baseline single-operator set, B1 expands the single-operator set, B2 adds exhaustive pairs, and A is the adaptive audit. Inflation is a percentage of the score range.

The main gain is the mean of each cell's **B2 minus B0** test inflation. The optional statistical check bootstraps the 31 cells with 20,000 resamples at seed 0. The records also include search-pool sizes and the evaluation count to reach 95% of the exhaustive reference when available.

## Fine-tuning

[training_metrics.jsonl](training_metrics.jsonl) records archived evaluation metrics by experiment, prompt, seed, and method. **qwen_primary** is the main eight-prompt, three-seed grid. **mistral_repeat** records the separate single-seed run. The other groups cover the P7 and P8 loss ablations, the four-prompt truncation and shuffle controls, and the P1 and P7 woven-edit runs for Qwen and Llama. Transfer metrics are kept with their corresponding training run.

Training Inv, Sens, and CVM use score-range units. QWK measures agreement. The statistical check takes the mean across the three Qwen seeds for each prompt and applies a two-sided paired Wilcoxon test across the eight prompts.

The archived core training results are run summaries. Re-evaluating the original checkpoints requires the original model state; this release supports recomputing aggregate results. The [training guide](../docs/rerun.md#fine-tune-a-scalar-grader) gives a fresh-run command.

## Human validation

[human_ratings.jsonl](human_ratings.jsonl) gives anonymized scores and local grouping numbers for P1 and P7.

- **probe_validity** covers 20 source essays per prompt, each rated in five versions by three raters. The output includes pairwise rater agreement and within-essay score shifts.
- **grader_alignment** covers 30 clean essays per prompt. It contains the ratings and the benchmark and grader scores mapped to the 1–6 scale for the published comparison with the human mean.

The released fields are scores and local grouping numbers. Get the source essays separately from their data providers.
