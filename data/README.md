# Obtain the essay datasets

Download the original files for a new audit or training run. The [offline paper check](../README.md#reproduce-the-main-results) uses the numeric artifacts in the repository and requires no dataset download.

## ASAP

1. Open the [original Hewlett Foundation ASAP competition data page](https://www.kaggle.com/competitions/asap-aes/data).
2. Sign in and accept the competition rules.
3. Extract the labeled **training_set_rel3.tsv** file to **data/raw/training_set_rel3.tsv**.

The audit reads the essay text, prompt, holistic score, and original rater columns. Keep the file's original encoding.

## PERSUADE 2.0

1. Download the [authors' essay-level holistic scores CSV](https://drive.google.com/file/d/10U558k6ocLeIRIwapDH-IqXjq0neK1R7/view).
2. Save **persuade_2.0_human_scores_demo_id_github.csv** to **data/raw/persuade_2.0/persuade_2.0_human_scores_demo_id_github.csv**.

The converter expects the one-row-per-essay file with **essay_id_comp**, **full_text**, **holistic_essay_score**, **prompt_name**, and **task**. The authors listed this file under holistic scores in their [original data README](https://github.com/scrosseye/persuade_corpus_2.0/blob/590bdbc547e022e430b0e98384c5c7cdd577c33d/README.md#persuade_corpus_20). Their current **Training set** link points to a separate discourse-element file. [Current source page and data terms](https://github.com/scrosseye/persuade_corpus_2.0)

## Check the input files

| Input file | SHA-256 of the version used in this release |
| --- | --- |
| training_set_rel3.tsv | cf04127eaff3224ce4aab64654e62e5738d3d672c61bb998546dd1674c60d312 |
| persuade_2.0_human_scores_demo_id_github.csv | a28abb40eae9075191ae58627132172a576bc21fed7595c76d8318d927b5024d |

The audit of PERSUADE uses the eight independent writing prompts. It uses **0.66** as the human-noise normalizer on the 1–6 scale. The paper obtains the constant from the disagreement of two overall-score raters in ELLIPSE and rescales from a four-point range to a five-point range. The examples supply this constant. [ELLIPSE distribution](https://github.com/scrosseye/ELLIPSE-Corpus)

Continue with the [audit instructions](../docs/rerun.md#run-a-prompted-audit). The preparation tools write local inputs under **data/**, which Git ignores apart from this guide.
