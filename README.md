# Accuracy Is Not Validity: Construct Validity Auditing for LLM Essay Graders

<p align="left">
  <a href="https://aaai.org/"><img src="https://img.shields.io/badge/AAAI-2027-blue.svg" alt="AAAI 2027"></a>
  <a href="https://arxiv.org/abs/2612.45094"><img src="https://img.shields.io/badge/arXiv-2612.45094-b31b1b.svg" alt="arXiv:2612.45094"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB.svg" alt="Python 3.9+ for offline reproduction">
</p>

Official code and numeric artifacts for **Accuracy Is Not Validity: Construct Validity Auditing for LLM Essay Graders** (AAAI 2027), by **Yaoshuo Wu**, **Haiqin Yang**, and **Zhong Ming**.

**Paper:** [arXiv:2612.45094](https://arxiv.org/abs/2612.45094) · [Camera-ready paper](paper/AAAI27_camera_ready.pdf) · [Supplementary material](paper/AAAI27_supplement.pdf) · [Full paper and supplementary material](paper/AAAI27_extended.pdf).

> **TL;DR** High agreement with human scores on clean essays (QWK) can coexist with score inflation from irrelevant text. The **Construct Validity Margin (CVM)** compares score drops from content degradation against inflation from irrelevant edits in units of single-human-rater noise. We audit eight open-weight LLM graders across ASAP and PERSUADE 2.0, test combined edits, and evaluate contrastive fine-tuning alongside its QWK and length-cue trade-offs.

<p align="center">
  <a href="assets/fig2_overview.pdf"><img src="assets/fig2_overview.png" alt="Overview of CVM evaluation, compositional stress testing, and contrastive fine-tuning" width="96%"></a>
</p>

## Quickstart

Offline reproduction uses **Python 3.9+** and the **Python standard library**.

~~~bash
git clone https://github.com/Potato0705/CVM.git
cd CVM
python -m scripts.reproduce_paper
~~~

The script verifies the SHA-256 hashes in [reproduction/manifest.json](reproduction/manifest.json) and prints the following headline results. An audit cell is one grader-prompt pair, and high QWK means at least 0.5.

| Analysis | Headline result |
| --- | --- |
| ASAP audit | 18 of 27 high-QWK cells have nonpositive CVM |
| PERSUADE 2.0 audit | 16 of 23 high-QWK cells have nonpositive CVM |
| Compositional stress test | +4.90 percentage points of score range over the single-operator baseline, across 31 cells |
| Qwen2.5-7B fine-tuning | Mean worst-operator CVM rises from +0.186 to +0.508 in score-range units |
| Human output validation | Contrastive-grader QWK against the internal human mean is 0.64 on P1 and P7 |

The paper also reports a retrospective grader-selection analysis on existing essays. On ASAP, CVM selection reduces test keyword attack success by **2.48 percentage points** compared with selection by positive gaming inflation alone (paired bootstrap 95% CI [0.58, 3.88], Section 3.3 and Appendix B.3).

Pass `--json` to print the per-prompt and per-grader tables as JSON. See the [artifact guide](reproduction/README.md) for file-to-table mappings and commands for confidence intervals and statistical tests.

## Run a New Experiment

Use **Python 3.12** for live audits, compositional search, and fine-tuning. Install the locked environment specified by [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock).

~~~bash
uv sync --locked
~~~

| Task | Requirements | Guide |
| --- | --- | --- |
| Prepare essay data | Original ASAP or PERSUADE 2.0 download | [Dataset links and local paths](data/README.md) |
| Audit a prompted grader | Essay data, an OpenRouter model ID, and an API key | [Run a prompted audit](docs/rerun.md#run-a-prompted-audit) |
| Run a composition check | ASAP audit output and the same anchor configuration | [Run a composition check](docs/rerun.md#run-a-composition-check) |
| Fine-tune a scalar grader | ASAP, base model weights, and a CUDA GPU with bfloat16 support | [Fine-tune a scalar grader](docs/rerun.md#fine-tune-a-scalar-grader) |

New live runs use your selected examples and current model endpoints. The included numeric artifacts provide the reference for the reported historical results.

## Code Map

| Component | Entry point |
| --- | --- |
| Data setup | [ASAP and PERSUADE inputs](scripts/prepare_cvm_inputs.py), [PERSUADE conversion and splits](scripts/prepare_persuade2.py) |
| Audit and CVM | [ASAP probe](scripts/analysis/ccv_gaming_probe.py), [PERSUADE probe](scripts/analysis/ccv_persuade_probe.py), [CVM calculation](scripts/analysis/ccv_score.py) |
| Composition | [Cell runner](scripts/analysis/run_h2_cell.py), [adaptive auditor](scripts/analysis/h2_auditor.py) |
| Fine-tuning | [Scalar grader and contrastive objectives](scripts/analysis/cvm_finetune_full.py) |
| Offline reproduction | [Reproduction script](scripts/reproduce_paper.py), [artifact manifest](reproduction/manifest.json) |

## Citation

If you use this work or its audit artifacts, please cite the version you used.

**AAAI 2027 Main Track** · [CITATION.cff](CITATION.cff)

~~~bibtex
@inproceedings{wu2027accuracy,
  title     = {Accuracy Is Not Validity: Construct Validity Auditing for {LLM} Essay Graders},
  author    = {Wu, Yaoshuo and Yang, Haiqin and Ming, Zhong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
~~~

**arXiv preprint with Appendices A–F (2026)** · [Export BibTeX](https://arxiv.org/bibtex/2612.45094)

~~~bibtex
@misc{wu2026accuracyvalidityconstructvalidity,
  title         = {Accuracy Is Not Validity: Construct Validity Auditing for {LLM} Essay Graders},
  author        = {Yaoshuo Wu and Haiqin Yang and Zhong Ming},
  year          = {2026},
  eprint        = {2612.45094},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.45094}
}
~~~

## License and Data Terms

Code in this repository is released under the [MIT License](LICENSE). Obtain the original essay corpora and base model weights from their providers under their respective terms. [Dataset guide](data/README.md) · [Model setup](docs/rerun.md#fine-tune-a-scalar-grader)
