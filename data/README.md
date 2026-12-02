# Obtain the essay datasets

Download the two corpora from their official sources. Place the extracted files under `data/raw/` from the repository root.

## ASAP

1. Open [The Hewlett Foundation's Kaggle Data page](https://www.kaggle.com/competitions/asap-aes/data).
2. Sign in and accept the competition rules.
3. Extract `training_set_rel3.tsv` to `data/raw/training_set_rel3.tsv`. Keep the original filename.

The audit reads the prompt number, essay text, holistic score, and original rater columns from this file. Generate an example anchor bank from the training part of fold 0:

~~~bash
uv run --locked python -m scripts.prepare_cvm_inputs --asap-prompt 7
~~~

The example writes `data/cvm_inputs/asap/p7/config.yaml` and `anchors.jsonl`. Use `--asap-prompt` multiple times for additional prompts.

## PERSUADE 2.0

1. Open the [PERSUADE 2.0 distribution maintained by the dataset authors](https://github.com/scrosseye/persuade_corpus_2.0).
2. Follow its **Training set** link and download the CSV with holistic essay scores.
3. Save `persuade_2.0_human_scores_demo_id_github.csv` under `data/raw/persuade_2.0/`.

~~~bash
uv run --locked python -m scripts.prepare_persuade2
uv run --locked python -m scripts.prepare_cvm_inputs --persuade-dir data/processed/persuade_2.0
~~~

The first command creates a local, compatible TSV and fold manifests. The second creates `data/cvm_inputs/persuade/prompt_banks.json` for independent writing prompts, with separate anchor and test records. It also writes the scoring configuration beside `anchors.jsonl`.

The files produced by these commands contain local research data. Git ignores downloaded and generated files in this directory. The example selections are deterministic, and can differ from the paper's archived selections.
