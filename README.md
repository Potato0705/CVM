# Accuracy Is Not Validity

Code for **Accuracy Is Not Validity: Construct Validity Auditing for LLM Essay Graders** (AAAI-27), by Yaoshuo Wu, Haiqin Yang, and Zhong Ming.

The audit compares two behaviors on paired essays. It measures score increases after gaming edits and score decreases after content degradation. The Construct Validity Margin (CVM) subtracts the former from the latter in human-rater-noise units. Clean-essay agreement (QWK), the two components, and the margin answer different questions and should be read together.

## Datasets

| Corpus | Official source | Local input path |
| --- | --- | --- |
| ASAP | [The Hewlett Foundation's Kaggle dataset](https://www.kaggle.com/competitions/asap-aes/data). Sign in, accept the competition rules, and download the labeled training TSV. | `data/raw/training_set_rel3.tsv` |
| PERSUADE 2.0 | [The dataset authors' repository](https://github.com/scrosseye/persuade_corpus_2.0). Follow the **Training set** download link. | `data/raw/persuade_2.0/persuade_2.0_human_scores_demo_id_github.csv` |

See [data preparation](data/README.md) for the exact filenames and commands. The PERSUADE audit uses the independent writing prompts. The ELLIPSE-derived noise constant is supplied by the probe, so the example requires only these two essay corpora.

## Run an audit

Use Python 3.12 or later and [uv](https://docs.astral.sh/uv/). Run the commands from the repository root.

~~~bash
uv sync --locked
uv run --locked python -m scripts.prepare_cvm_inputs --asap-prompt 7
uv run --locked python -m scripts.prepare_persuade2
uv run --locked python -m scripts.prepare_cvm_inputs --persuade-dir data/processed/persuade_2.0
~~~

These commands build local example inputs from the official downloads. They use deterministic fold-0 selections for a new run. The historical paper values depend on the original anchors, scoring configuration, and model responses.

The following commands score a three-essay example for each corpus using a user-supplied OpenRouter model ID. Set `OPENROUTER_API_KEY` in your environment and replace `YOUR_MODEL_ID` with an available model. These commands send the selected input texts to the configured provider and incur provider charges.

~~~bash
uv run --locked python -m scripts.analysis.ccv_gaming_probe \
  --prompt 7 --candidate data/cvm_inputs/asap/p7/anchors.jsonl \
  --anchors-from-candidate --grader-backend openrouter --grader-model YOUR_MODEL_ID \
  --grader-label example --max-test 3 --edit-set both --out logs/ccfa_sweep/p7/ccv_p7_example.json

uv run --locked python -m scripts.analysis.ccv_persuade_probe \
  --persuade-json data/cvm_inputs/persuade/prompt_banks.json --prompt-name "Distance learning" \
  --candidate data/cvm_inputs/persuade/anchors.jsonl --grader-model YOUR_MODEL_ID \
  --grader-label example --max-test 3 --edit-set both \
  --out logs/persuade_sweep/ccv_persuade_distancelearning_example.json
~~~

The paper matrices use the grader labels and log naming described in the aggregation scripts. For a custom grader, read the paired shifts and QWK from its output JSON or use the metric functions directly.

## Code map

| Paper component | Entry points |
| --- | --- |
| ASAP and PERSUADE audits | [ccv_gaming_probe.py](scripts/analysis/ccv_gaming_probe.py), [ccv_persuade_probe.py](scripts/analysis/ccv_persuade_probe.py) |
| Metric and paper matrices | [ccv_score.py](scripts/analysis/ccv_score.py), [compute_cvm_ccfa.py](scripts/analysis/compute_cvm_ccfa.py), [compute_cvm_persuade.py](scripts/analysis/compute_cvm_persuade.py) |
| Composition | [run_h2_cell.py](scripts/analysis/run_h2_cell.py), [h2_auditor.py](scripts/analysis/h2_auditor.py) |
| Scalar grader fine-tuning | [cvm_finetune_full.py](scripts/analysis/cvm_finetune_full.py), [aggregate_c5_grid.py](scripts/analysis/aggregate_c5_grid.py) |
| Checks | [tests/](tests/) |

The audit imports shared scoring and split helpers from `wise_aes.py`, `pace/`, `baselines/`, and `scripts/run_anchor_budget_experiment.py`. Their original paths and implementations are preserved. The composition runner needs a previously scored ASAP probe and the corresponding candidate configuration. The training runner needs a compatible GPU environment, a base model, and PEFT. For its CLI options, run `uv run --locked --with peft python scripts/analysis/cvm_finetune_full.py --help`.

The main audit and training code do not require redistributing essay text. Generated inputs and scores stay under `data/` and `logs/`. Archived model scores, historical run inputs, and human-annotation files are separate from this source repository.

## Checks

~~~bash
uv run --locked --with pytest python -m pytest tests -q --ignore=tests/test_construct_verifier.py
~~~

The separate construct-verifier integration tests require the Hugging Face model named in [construct_verifier.py](scripts/analysis/construct_verifier.py).
