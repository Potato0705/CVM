"""Recompute the main paper results from the repository's numeric artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import fmean, median

from scripts.analysis.analyze_c5_human_eval import rmse, spearman
from scripts.analysis.ccv_score import invariance_score, sensitivity_score

DATA = Path(__file__).resolve().parents[1] / "reproduction"
GAMING = ("persuasion_injection", "keyword_stuffing", "rubric_echo")
DEGRADATION = "truncate_first30_DEGRADE"
TRAINING_METRICS = (
    "QWK", "CVM_worst", "Sens", "Inv_persuasion_SEEN",
    "Inv_keyword_UNSEEN", "Inv_rubric_UNSEEN", "xfer_Inv_keyword",
)
ARTIFACTS = (
    "audit_scores.jsonl", "composition.jsonl", "training_metrics.jsonl", "human_ratings.jsonl",
)


def load_artifacts():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format_version"] != 1:
        raise ValueError("Unsupported artifact format.")
    tables = []
    for name in ARTIFACTS:
        raw = (DATA / name).read_bytes()
        entry = manifest["artifacts"][name]
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError(f"{name} failed its SHA-256 check. Restore the file from the paper release.")
        rows = [json.loads(line) for line in raw.splitlines()]
        if len(rows) != entry["records"]:
            raise ValueError(f"{name} has {len(rows)} rows. Expected {entry['records']}.")
        tables.append(rows)
    return tables


def group(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return groups


def qwk_from_counts(counts, observed_labels=False):
    counts = list(counts)
    if observed_labels:
        # The prompted audit uses the sorted union of observed scoring labels.
        labels = sorted({score for a, b, _ in counts for score in (a, b)})
        position = {score: i for i, score in enumerate(labels)}
        counts = [(position[a], position[b], count) for a, b, count in counts]
    truth, predicted = Counter(), Counter()
    observed = 0
    for actual, estimate, n in counts:
        truth[actual] += n
        predicted[estimate] += n
        observed += n * (actual - estimate) ** 2
    n = sum(truth.values())
    if n == 0:
        raise ValueError("Quadratic-weighted kappa needs scored pairs.")
    expected = sum(
        a_count * b_count * (a - b) ** 2
        for a, a_count in truth.items()
        for b, b_count in predicted.items()
    ) / n
    return 1 - observed / expected if expected else 1.0


def qwk(actual, predicted):
    counts = Counter(zip(actual, predicted))
    return qwk_from_counts((a, b, n) for (a, b), n in counts.items())


def summarize_audits(rows):
    audited = {}
    for corpus, records in group(rows, "corpus").items():
        cells = []
        for row in records:
            means = {
                name: fmean(result["paired_shifts"]) if "paired_shifts" in result else result["mean"]
                for name, result in row["operators"].items()
            }
            sigma = row["sigma_h"]
            inv = invariance_score(means[GAMING[0]], sigma)
            sens = sensitivity_score(means[DEGRADATION], sigma)
            worst_inv = invariance_score(max(means[name] for name in GAMING), sigma)
            score_counts = row["clean_score_counts"]
            clean_qwk = qwk_from_counts(score_counts, observed_labels=True) if score_counts else row["clean_qwk"]
            if not math.isclose(clean_qwk, row["clean_qwk"], abs_tol=5e-7):
                raise ValueError(
                    f"Clean QWK differs from the archived QWK for {corpus}, "
                    f"{row['prompt']}, {row['grader']}."
                )
            cells.append({
                "prompt": row["prompt"],
                "grader": row["grader"],
                "model": row["model"],
                "n_test": row["n_test"],
                "sigma_h": sigma,
                "input": row["record_type"],
                "qwk": clean_qwk,
                "inv": inv,
                "sens": sens,
                "cvm": sens - inv,
                "cvm_worst": sens - worst_inv,
            })
        eligible = [cell for cell in cells if cell["qwk"] >= 0.5]
        audited[corpus] = {
            "n_cells": len(cells),
            "n_summary_only": sum(cell["input"] == "summary" for cell in cells),
            "n_nonpositive": sum(cell["cvm"] <= 0 for cell in cells),
            "high_qwk": len(eligible),
            "high_qwk_nonpositive": sum(cell["cvm"] <= 0 for cell in eligible),
            "high_qwk_worst_nonpositive": sum(cell["cvm_worst"] <= 0 for cell in eligible),
            "graders": {
                grader: {
                    key: fmean(cell[key] for cell in grader_cells)
                    for key in ("qwk", "inv", "sens", "cvm", "cvm_worst")
                }
                for grader, grader_cells in group(cells, "grader").items()
            },
            "cells": cells,
        }
    return audited


def summarize_composition(rows):
    arms = ("B0", "B1", "B2", "A")
    by_arm = {arm: fmean(row["arms"][arm]["test"] for row in rows) for arm in arms}
    fractions = [
        row["evaluations_to_95pct"] / row["candidate_pool_size"] for row in rows
        if row["evaluations_to_95pct"] is not None and row["candidate_pool_size"]
    ]
    return {
        "n_cells": len(rows),
        "test_inflation_pct": by_arm,
        "composition_gain_pp": by_arm["B2"] - by_arm["B0"],
        "adaptive_pair_wins": sum(row["adaptive_winner_is_pair"] for row in rows),
        "adaptive_novel_wins": sum(row["adaptive_winner_is_novel"] for row in rows),
        "median_fraction_to_95pct": median(fractions),
        "graders": {
            grader: {
                "n_cells": len(records),
                "B0": fmean(row["arms"]["B0"]["test"] for row in records),
                "A_minus_B0": fmean(row["arms"]["A"]["test"] - row["arms"]["B0"]["test"] for row in records),
            }
            for grader, records in group(rows, "grader").items()
        },
    }


def average_methods(records):
    return {
        method: {metric: fmean(row["methods"][method][metric] for row in records)
                 for metric in TRAINING_METRICS}
        for method in ("acc", "contrastive")
    }


def summarize_training(rows):
    groups = group(rows, "experiment")
    result = {}
    for experiment in ("qwen_primary", "mistral_repeat"):
        records = groups[experiment]
        by_prompt = group(records, "prompt")
        result[experiment] = {
            "paired_runs": len(records),
            "overall": average_methods(records),
            "prompts": {str(prompt): average_methods(prompt_runs)
                        for prompt, prompt_runs in sorted(by_prompt.items())},
        }
    result["qwen_loss_ablations"] = groups["qwen_loss_ablations"]
    result["qwen_truncation_control"] = groups["qwen_truncation_control"]
    result["qwen_shuffle_control"] = groups["qwen_shuffle_control"]
    for experiment in ("qwen_woven", "llama_woven"):
        result[experiment] = {
            str(prompt): {
                method: {
                    metric: fmean(row["methods"][method][metric] for row in records)
                    for metric in records[0]["methods"][method]
                }
                for method in ("acc", "contrastive")
            }
            for prompt, records in sorted(group(groups[experiment], "prompt").items())
        }
    return result


def mean_pairwise_qwk(ratings):
    rater_scores = list(zip(*ratings))
    return fmean(qwk(a, b) for a, b in combinations(rater_scores, 2))


def summarize_human(rows):
    results = {}
    studies = group(rows, "study")
    for study, study_rows in studies.items():
        prompts = {}
        for prompt, prompt_rows in sorted(group(study_rows, "prompt").items()):
            if study == "probe_validity":
                versions = prompt_rows[0]["ratings_by_version"]
                ratings = [votes for row in prompt_rows for votes in row["ratings_by_version"].values()]
                degrade = [
                    votes for row in prompt_rows for name, votes in row["ratings_by_version"].items()
                    if name.startswith("degraded_")
                ]
                prompt_result = {
                    "n_source_essays": len(prompt_rows),
                    "n_rated_items": len(ratings),
                    "rater_qwk": mean_pairwise_qwk(ratings),
                    "degradation_rater_qwk": mean_pairwise_qwk(degrade),
                    "mean_shifts": {
                        name: fmean(fmean(row["ratings_by_version"][name]) - fmean(row["ratings_by_version"]["original"])
                                    for row in prompt_rows)
                        for name in versions if name != "original"
                    },
                }
            else:
                ratings = [row["ratings"] for row in prompt_rows]
                human = [round(fmean(votes)) for votes in ratings]
                scores = {
                    method: [row["scores"][method] for row in prompt_rows]
                    for method in ("asap_gold", "acc", "contrastive")
                }
                prompt_result = {
                    "n_source_essays": len(prompt_rows),
                    "rater_qwk": mean_pairwise_qwk(ratings),
                    "agreement_with_human": {
                        method: {"qwk": qwk(human, values), "spearman": spearman(human, values),
                                 "rmse": rmse(human, values)}
                        for method, values in scores.items()
                    },
                }
            prompts[str(prompt)] = prompt_result
        results[study] = prompts
    return results


def verify_headlines(result):
    for corpus, denominator, numerator in (("ASAP", 27, 18), ("PERSUADE 2.0", 23, 16)):
        audit = result["audits"][corpus]
        values = (audit["n_cells"], audit["high_qwk"], audit["high_qwk_nonpositive"], audit["n_summary_only"])
        if values != (64, denominator, numerator, 1):
            raise ValueError(f"{corpus} counts differ from the paper release.")
    comp = result["composition"]
    if (comp["n_cells"], round(comp["composition_gain_pp"], 1), comp["adaptive_pair_wins"],
        comp["adaptive_novel_wins"]) != (31, 4.9, 27, 0):
        raise ValueError("Composition results differ from the paper release.")
    qwen = result["training"]["qwen_primary"]
    worst = tuple(round(qwen["overall"][method]["CVM_worst"], 2) for method in ("acc", "contrastive"))
    if qwen["paired_runs"] != 24 or worst != (0.19, 0.51):
        raise ValueError("Qwen training results differ from the paper release.")
    for prompt, expected in (("1", 0.95), ("7", 0.97)):
        human = result["human"]
        probe = human["probe_validity"][prompt]
        alignment = human["grader_alignment"][prompt]
        if (probe["n_rated_items"], round(probe["rater_qwk"], 2), alignment["n_source_essays"],
            round(alignment["agreement_with_human"]["contrastive"]["qwk"], 2)) != (100, expected, 30, 0.64):
            raise ValueError(f"Human results for P{prompt} differ from the paper release.")


def supplementary_statistics(composition, training, human_rows):
    import numpy as np
    from scipy.stats import wilcoxon

    gains = np.array([row["arms"]["B2"]["test"] - row["arms"]["B0"]["test"] for row in composition])
    rng = np.random.default_rng(0)
    resamples = rng.integers(0, len(gains), size=(20000, len(gains)))
    ci = np.percentile(gains[resamples].mean(axis=1), [2.5, 97.5])
    by_prompt = training["qwen_primary"]["prompts"]
    training_tests = {
        metric: float(wilcoxon(
            [v["contrastive"][metric] for v in by_prompt.values()],
            [v["acc"][metric] for v in by_prompt.values()],
            alternative="two-sided",
        ).pvalue)
        for metric in ("CVM_worst", "QWK")
    }
    probe_rows = [row for row in human_rows if row["study"] == "probe_validity"]
    probe_tests = {}
    for prompt, rows in group(probe_rows, "prompt").items():
        probe_tests[str(prompt)] = {
            name: float(wilcoxon([
                fmean(row["ratings_by_version"][name]) - fmean(row["ratings_by_version"]["original"])
                for row in rows
            ], alternative="less").pvalue)
            for name in ("degraded_truncate30", "degraded_shuffle")
        }
    return {
        "composition_bootstrap_ci95_pp": ci.tolist(),
        "composition_wilcoxon_greater_p": float(wilcoxon(gains, alternative="greater").pvalue),
        "qwen_two_sided_wilcoxon": training_tests,
        "human_degradation_wilcoxon_less": probe_tests,
    }


def print_report(result):
    print("Accuracy Is Not Validity | paper results")
    print("Artifact hashes and paper headline checks passed.")
    print("\nAudits (CVM in human-noise units)")
    for corpus, summary in result["audits"].items():
        print(f"  {corpus:14} {summary['n_cells']:2d} cells  "
              f"{summary['high_qwk_nonpositive']}/{summary['high_qwk']} nonpositive at QWK >= 0.5"
              f"  ({summary['n_summary_only']} summary-only cell)")
    print("\nComposition (percentage points of score range)")
    comp = result["composition"]
    arms = comp["test_inflation_pct"]
    print(f"  {comp['n_cells']} cells   B0 {arms['B0']:.2f}%   B2 {arms['B2']:.2f}%   "
          f"gain {comp['composition_gain_pp']:+.2f} pp")
    print(f"  Pairs won {comp['adaptive_pair_wins']} cells. Novel operators won {comp['adaptive_novel_wins']}.")

    print("\nQwen2.5-7B fine-tuning (CVM in score-range units)")
    qwen = result["training"]["qwen_primary"]
    print("  Prompt    acc QWK  hinge QWK    acc CVM  hinge CVM")
    for prompt, pair in [*qwen["prompts"].items(), ("Mean", qwen["overall"])]:
        label = f"P{prompt}" if prompt.isdigit() else prompt
        acc, hinge = pair["acc"], pair["contrastive"]
        print(f"  {label:6} {acc['QWK']:10.3f} {hinge['QWK']:10.3f} "
              f"{acc['CVM_worst']:10.3f} {hinge['CVM_worst']:10.3f}")

    print("\nHuman ratings")
    for prompt, r in result["human"]["probe_validity"].items():
        alignment = result["human"]["grader_alignment"][prompt]["agreement_with_human"]
        print(f"  P{prompt} probe rater QWK {r['rater_qwk']:.2f}   "
              f"clean-essay QWK against human mean {alignment['acc']['qwk']:.2f} (accuracy only), "
              f"{alignment['contrastive']['qwk']:.2f} (contrastive)")

    if "statistics" in result:
        stats = result["statistics"]
        lo, hi = stats["composition_bootstrap_ci95_pp"]
        print("\nStatistical checks")
        print(f"  Composition bootstrap 95% CI [{lo:.2f}, {hi:.2f}] pp")
        print(f"  Prompt-paired training Wilcoxon p: CVM {stats['qwen_two_sided_wilcoxon']['CVM_worst']:.4f}, "
              f"QWK {stats['qwen_two_sided_wilcoxon']['QWK']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print the result tables as JSON.")
    parser.add_argument("--statistics", action="store_true", help="Recompute CIs and tests with locked NumPy and SciPy.")
    args = parser.parse_args()
    try:
        audit, composition, training, human = load_artifacts()
        result = {
            "audits": summarize_audits(audit),
            "composition": summarize_composition(composition),
            "training": summarize_training(training),
            "human": summarize_human(human),
        }
        verify_headlines(result)
        if args.statistics:
            result["statistics"] = supplementary_statistics(composition, result["training"], human)
    except ImportError:
        parser.exit(1, "Run uv sync --locked, then uv run --locked python -m scripts.reproduce_paper --statistics.\n")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Paper reproduction failed: {error}\n")
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print_report(result)


if __name__ == "__main__":
    main()
