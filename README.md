# Accuracy Is Not Validity

Code and numeric artifacts for **Accuracy Is Not Validity: Construct Validity Auditing for LLM Essay Graders** (AAAI 2027), by Yaoshuo Wu, Haiqin Yang, and Zhong Ming.

The audit measures score increases after gaming edits and score decreases after content degradation. The Construct Validity Margin (CVM) compares these responses in human-rater-noise units. Quadratic-weighted kappa (QWK) measures agreement on the original essays.

## Reproduce the main results

Open a checkout or a downloaded copy of this repository. Run this command from the repository root with Python 3.9 or later.

~~~bash
python -m scripts.reproduce_paper
~~~

The command uses the included numeric artifacts. You can run it offline with the Python standard library. It checks the artifact hashes and prints the results below. An audit cell is one grader and prompt. High QWK means 0.5 or higher.

| Analysis | Result |
| --- | --- |
| ASAP audit | 18 of 27 high-QWK cells have nonpositive CVM |
| PERSUADE 2.0 audit | 16 of 23 high-QWK cells have nonpositive CVM |
| Composition | +4.90 percentage points of the score range over the single-operator baseline, across 31 cells |
| Qwen2.5-7B fine-tuning | Mean worst-operator CVM of 0.186 for accuracy-only training and 0.508 for contrastive training, in score-range units |
| Human evaluation | Contrastive-grader QWK against the human mean is 0.64 on both rated prompts |

Add **--json** for the per-prompt and per-grader tables. The [artifact guide](reproduction/README.md) identifies which paper results each file supports and gives the command for confidence intervals and statistical tests.

## Run a new experiment

| Task | What you need | Guide |
| --- | --- | --- |
| Prepare essay data | The original ASAP or PERSUADE 2.0 download | [Dataset links and local paths](data/README.md) |
| Audit a prompted grader | Essay data, Python 3.12, and an OpenRouter model and key for the example | [Run a small audit on either corpus](docs/rerun.md#run-a-prompted-audit) |
| Run a composition check | An ASAP audit output and the same anchor configuration | [Run a composition check](docs/rerun.md#run-a-composition-check) |
| Train a scalar grader | ASAP, the base model, and a CUDA GPU with bfloat16 support | [Fine-tune a scalar grader](docs/rerun.md#fine-tune-a-scalar-grader) |

New model runs use your selected examples and current model endpoints. The numeric artifacts are the reference for the reported historical results.

## Code map

| Component | Entry point |
| --- | --- |
| Data setup | [ASAP and PERSUADE example inputs](scripts/prepare_cvm_inputs.py), [PERSUADE conversion and splits](scripts/prepare_persuade2.py) |
| Audit and CVM | [ASAP probe](scripts/analysis/ccv_gaming_probe.py), [PERSUADE probe](scripts/analysis/ccv_persuade_probe.py), [CVM calculation](scripts/analysis/ccv_score.py) |
| Composition | [Cell runner](scripts/analysis/run_h2_cell.py), [auditor](scripts/analysis/h2_auditor.py) |
| Fine-tuning | [Scalar grading model and objectives](scripts/analysis/cvm_finetune_full.py) |
| Offline results | [Reproduction command](scripts/reproduce_paper.py), [artifact manifest](reproduction/manifest.json) |

## Citation and license

Use the paper citation in [CITATION.cff](CITATION.cff). The code is available under the [MIT License](LICENSE). Obtain the original corpora and base model weights from their providers under their respective terms. [Dataset guide](data/README.md) · [Model setup](docs/rerun.md#fine-tune-a-scalar-grader)
