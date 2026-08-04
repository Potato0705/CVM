"""Phase 0: validation-oracle ceiling analysis for ICAR feasibility.

Mode 1 (--mode offline):
    Aggregate existing APRC candidate pool data across all seeds.
    No LLM needed. Produces per-prompt pool oracle, APRC-selected QWK,
    and anchor-choice sensitivity analysis using validation-side `val_sel_qwk`.

Mode 2 (--mode random_sample):
    Generate and score random k=9 anchor banks from D_tr.
    Requires GPU for LLM inference. Scores only `V_sel` and compares against
    the existing validation pool oracle.

This script must not use test labels for candidate generation, method
selection, or go/no-go decisions. A hindsight test oracle can be reported only
after the method is frozen, as a posthoc diagnostic upper bound.

Usage:
    python scripts/phase0_oracle_ceiling.py --mode offline
    python scripts/phase0_oracle_ceiling.py --mode random_sample --prompts 2 4 7 --n-banks 30
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LOGS_ROOT = REPO_ROOT / "logs" / "anchor_budget_fullfold_aprc_oag"

PROMPT_SCORE_RANGES = {
    1: (2, 12), 2: (1, 6), 3: (0, 3), 4: (0, 3),
    5: (0, 4), 6: (0, 4), 7: (2, 24), 8: (0, 60),
}


# ---------------------------------------------------------------------------
# Part 1: Offline analysis of existing candidate pools
# ---------------------------------------------------------------------------

def find_all_candidate_files() -> List[Path]:
    return sorted(LOGS_ROOT.rglob("oag_rc_candidates.jsonl"))


def parse_run_dir(path: Path) -> Optional[Dict[str, int]]:
    """Extract prompt, fold, seed from a path like .../p2_fold0_seed101/..."""
    for part in path.parts:
        m = re.match(r"p(\d+)_fold(\d+)_seed(\d+)", part)
        if m:
            return {
                "prompt": int(m.group(1)),
                "fold": int(m.group(2)),
                "seed": int(m.group(3)),
            }
    return None


def load_candidates(path: Path) -> List[Dict[str, Any]]:
    candidates = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    return candidates


def offline_analysis() -> Dict[str, Any]:
    """Aggregate existing candidate data and compute validation oracle ceilings."""
    candidate_files = find_all_candidate_files()
    if not candidate_files:
        print("[ERROR] No oag_rc_candidates.jsonl files found under", LOGS_ROOT)
        return {}

    print(f"Found {len(candidate_files)} candidate files.")

    # Collect per (prompt, seed) candidate data
    # Structure: data[prompt][seed] = [list of candidate dicts]
    data: Dict[int, Dict[int, List[Dict]]] = defaultdict(lambda: defaultdict(list))

    for path in candidate_files:
        meta = parse_run_dir(path)
        if meta is None:
            continue
        candidates = load_candidates(path)
        data[meta["prompt"]][meta["seed"]].extend(candidates)

    results = {}
    print()
    print("=" * 90)
    print("  Phase 0: Validation Oracle Ceiling Analysis (Offline)")
    print("=" * 90)

    # Header
    print()
    fmt = "{:<6} {:>5} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}"
    print(fmt.format(
        "Prompt", "Seeds", "APRC Sel", "k9 Oracle", "All Oracle",
        "k9 Min", "k9 Range", "k9 Std",
    ))
    print("-" * 90)

    summary_rows = []

    for prompt_id in sorted(data.keys()):
        seeds = data[prompt_id]
        per_seed_aprc = []
        per_seed_k9_oracle = []
        per_seed_all_oracle = []
        all_k9_qwks = []
        per_seed_details = []

        for seed in sorted(seeds.keys()):
            candidates = seeds[seed]

            # k=9 candidates (excluding no_anchor k=0)
            k9_cands = [c for c in candidates if c.get("k", 0) == 9]
            # All candidates
            all_cands = candidates

            # APRC selected: cert-pass with highest objective
            cert_pass = [c for c in candidates if c.get("oag_rc_risk_certificate_pass", False)]
            if cert_pass:
                aprc_winner = max(cert_pass, key=lambda c: c.get("oag_rc_objective", 0))
                per_seed_aprc.append(aprc_winner["val_sel_qwk"])
            else:
                per_seed_aprc.append(0.0)

            # k=9 oracle: best val_sel_qwk among k=9
            if k9_cands:
                k9_qwks = [c["val_sel_qwk"] for c in k9_cands]
                per_seed_k9_oracle.append(max(k9_qwks))
                all_k9_qwks.extend(k9_qwks)
            else:
                per_seed_k9_oracle.append(0.0)

            # Unconstrained oracle: best val_sel_qwk across all budgets
            if all_cands:
                per_seed_all_oracle.append(max(c["val_sel_qwk"] for c in all_cands))
            else:
                per_seed_all_oracle.append(0.0)

            per_seed_details.append({
                "seed": seed,
                "n_candidates": len(candidates),
                "n_k9": len(k9_cands),
                "n_cert_pass": len(cert_pass),
                "aprc_qwk": per_seed_aprc[-1],
                "aprc_winner_id": aprc_winner["candidate_id"] if cert_pass else None,
                "k9_oracle_qwk": per_seed_k9_oracle[-1],
                "all_oracle_qwk": per_seed_all_oracle[-1],
                "k9_qwks": [c["val_sel_qwk"] for c in k9_cands] if k9_cands else [],
            })

        avg_aprc = float(np.mean(per_seed_aprc)) if per_seed_aprc else 0
        avg_k9_oracle = float(np.mean(per_seed_k9_oracle)) if per_seed_k9_oracle else 0
        avg_all_oracle = float(np.mean(per_seed_all_oracle)) if per_seed_all_oracle else 0
        k9_min = min(all_k9_qwks) if all_k9_qwks else 0
        k9_max = max(all_k9_qwks) if all_k9_qwks else 0
        k9_std = float(np.std(all_k9_qwks)) if all_k9_qwks else 0

        print(fmt.format(
            f"P{prompt_id}",
            len(seeds),
            f"{avg_aprc:.3f}",
            f"{avg_k9_oracle:.3f}",
            f"{avg_all_oracle:.3f}",
            f"{k9_min:.3f}",
            f"{k9_max - k9_min:.3f}",
            f"{k9_std:.3f}",
        ))

        summary_rows.append({
            "prompt": prompt_id,
            "n_seeds": len(seeds),
            "avg_aprc_sel_qwk": avg_aprc,
            "avg_k9_oracle_qwk": avg_k9_oracle,
            "avg_all_oracle_qwk": avg_all_oracle,
            "k9_qwk_min": k9_min,
            "k9_qwk_max": k9_max,
            "k9_qwk_std": k9_std,
            "k9_qwk_range": k9_max - k9_min,
            "headroom_k9": avg_k9_oracle - avg_aprc,
            "headroom_all": avg_all_oracle - avg_aprc,
            "per_seed": per_seed_details,
        })

    print("-" * 90)

    # Compute averages
    if summary_rows:
        avg_aprc_all = np.mean([r["avg_aprc_sel_qwk"] for r in summary_rows])
        avg_k9_all = np.mean([r["avg_k9_oracle_qwk"] for r in summary_rows])
        avg_all_all = np.mean([r["avg_all_oracle_qwk"] for r in summary_rows])
        print(fmt.format(
            "Avg", "",
            f"{avg_aprc_all:.3f}",
            f"{avg_k9_all:.3f}",
            f"{avg_all_all:.3f}",
            "", "", "",
        ))

    print()
    print("Headroom Analysis on V_sel:")
    print(f"  {'Prompt':<8} {'APRC->k9 Oracle':>16} {'APRC->All Oracle':>16} {'Verdict':>20}")
    print("  " + "-" * 64)
    for row in summary_rows:
        h_k9 = row["headroom_k9"]
        h_all = row["headroom_all"]
        if h_k9 > 0.03:
            verdict = "HEADROOM EXISTS"
        elif h_k9 > 0.01:
            verdict = "marginal"
        else:
            verdict = "limited"
        print(f"  P{row['prompt']:<7} {h_k9:>+16.3f} {h_all:>+16.3f} {verdict:>20}")

    print()

    # Per-seed detail for target prompts (P2, P4, P7)
    print("=" * 90)
    print("  Per-Seed Detail for Target Prompts")
    print("=" * 90)
    for row in summary_rows:
        if row["prompt"] not in (2, 4, 7):
            continue
        print(f"\n  P{row['prompt']} (score range {PROMPT_SCORE_RANGES[row['prompt']]})")
        print(f"  {'Seed':>6} {'APRC Sel':>10} {'Winner ID':>35} {'k9 Oracle':>10} "
              f"{'Gap':>8} {'k9 Cands':>8}")
        print("  " + "-" * 80)
        for sd in row["per_seed"]:
            gap = sd["k9_oracle_qwk"] - sd["aprc_qwk"]
            winner = sd["aprc_winner_id"] or "none"
            if len(winner) > 33:
                winner = winner[:30] + "..."
            print(f"  {sd['seed']:>6} {sd['aprc_qwk']:>10.3f} {winner:>35} "
                  f"{sd['k9_oracle_qwk']:>10.3f} {gap:>+8.3f} {sd['n_k9']:>8}")

    print()

    # APRC winner family distribution
    print("=" * 90)
    print("  APRC Winner Family Distribution (across all prompts and seeds)")
    print("=" * 90)
    family_counts: Dict[str, int] = defaultdict(int)
    for row in summary_rows:
        for sd in row["per_seed"]:
            if sd["aprc_winner_id"]:
                family = sd["aprc_winner_id"].rsplit("_k", 1)[0] if "_k" in sd["aprc_winner_id"] else sd["aprc_winner_id"]
                family_counts[family] += 1
    for family, count in sorted(family_counts.items(), key=lambda x: -x[1]):
        print(f"  {family:>45}: {count}")
    print()

    results = {
        "mode": "offline",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_candidate_files": len(candidate_files),
        "prompts": summary_rows,
    }
    return results


# ---------------------------------------------------------------------------
# Part 2: Random Sampling (requires LLM inference on GPU server)
# ---------------------------------------------------------------------------

OFFICIAL_CRITERIA = (
    "Evaluate the essay holistically based on content, organization, "
    "and language use. Reward clear position, relevant development, coherent "
    "organization, sentence control, and effective language. Penalize thin "
    "development, weak organization, severe language problems, and off-topic "
    "responses.\n"
)

MAX_SCORE_CONTRACT = (
    "The maximum score is attainable. Do not reserve the maximum score only "
    "for flawless essays. If the essay is comparable to or stronger than the "
    "high-score anchor in content, organization, and language use, assign a "
    "score near the top of the range, including the maximum score when "
    "appropriate.\n"
)


def build_config_for_prompt(prompt_id: int) -> Dict[str, Any]:
    """Build config matching formal APRC-OAG runs."""
    score_min, score_max = PROMPT_SCORE_RANGES[prompt_id]
    return {
        "model": {"name": "models/Meta-Llama-3.1-8B-Instruct"},
        "data": {
            "asap_path": "data/raw/training_set_rel3.tsv",
            "essay_set": prompt_id,
            "score_min": score_min,
            "score_max": score_max,
        },
        "induction": {
            "enabled": False,
            "official_criteria": OFFICIAL_CRITERIA,
        },
        "llm": {
            "local_backend_enabled": True,
            "temperature_scoring": 0.0,
            "max_new_tokens_scoring": 192,
            "max_new_tokens_reflection": 512,
            "max_new_tokens_induction": 512,
            "protocol_cache_enabled": True,
        },
        "debug": {"enabled": False, "stratified": True, "seed": 101},
        "pace": {
            "enabled": False,
            "model_path": "models/Meta-Llama-3.1-8B-Instruct",
            "load_in_4bit": False,
            "dtype": "bfloat16",
        },
        "evolution": {
            "max_score_contract_enabled": True,
            "max_score_contract_text": MAX_SCORE_CONTRACT,
        },
        "rag": {"enabled": False, "model_name": "all-MiniLM-L6-v2"},
    }


def load_config_for_prompt(prompt_id: int) -> Dict[str, Any]:
    """Load config from logs, or build one matching formal runs."""
    import yaml
    pattern = f"p{prompt_id}_fold0_seed101"
    for cfg_path in LOGS_ROOT.rglob("config.yaml"):
        if pattern in str(cfg_path) and "oag_risk_controlled" not in cfg_path.parent.name:
            with open(cfg_path, encoding="utf-8") as f:
                return yaml.safe_load(f)
    for cfg_path in LOGS_ROOT.rglob("config.yaml"):
        if f"p{prompt_id}_fold0" in str(cfg_path) and "oag_risk_controlled" not in cfg_path.parent.name:
            with open(cfg_path, encoding="utf-8") as f:
                return yaml.safe_load(f)
    print(f"  [INFO] No log config for P{prompt_id}, using built-in config")
    return build_config_for_prompt(prompt_id)


def generate_random_anchor_bank(
    train_data: List[Dict],
    k: int,
    score_min: int,
    score_max: int,
    rng: random.Random,
    ensure_coverage: bool = True,
) -> List[Dict]:
    """Sample k essays from train as a random anchor bank.

    If ensure_coverage=True, sample k evenly-spaced score levels from the
    full range, then pick one random essay per sampled level. This ensures
    wide-range prompts (e.g. P7: 2-24) get coverage across the full scale
    rather than just the lowest k levels.
    """
    by_score: Dict[int, List[Dict]] = defaultdict(list)
    for item in train_data:
        s = int(item["domain1_score"])
        if score_min <= s <= score_max:
            by_score[s].append(item)

    selected = []
    used_ids = set()

    if ensure_coverage:
        scores_present = sorted(by_score.keys())
        n_levels = len(scores_present)

        if n_levels <= k:
            # Can cover all levels — pick one per level
            target_scores = list(scores_present)
        else:
            # More levels than budget — sample k evenly-spaced levels
            # Always include min and max, fill in between
            indices = np.linspace(0, n_levels - 1, k, dtype=int)
            # Add randomness: jitter indices by ±1
            jittered = []
            for idx in indices:
                lo = max(0, idx - 1)
                hi = min(n_levels - 1, idx + 1)
                jittered.append(rng.randint(lo, hi))
            target_scores = sorted(set(scores_present[i] for i in jittered))

        for s in target_scores:
            if len(selected) >= k:
                break
            candidates = [x for x in by_score[s] if x["essay_id"] not in used_ids]
            if candidates:
                pick = rng.choice(candidates)
                selected.append(pick)
                used_ids.add(pick["essay_id"])

    remaining = k - len(selected)
    if remaining > 0:
        pool = [x for x in train_data if x["essay_id"] not in used_ids]
        if len(pool) >= remaining:
            extras = rng.sample(pool, remaining)
        else:
            extras = pool
        selected.extend(extras)
        used_ids.update(x["essay_id"] for x in extras)

    return selected[:k]


def random_sample_analysis(
    prompts: List[int],
    n_banks: int = 30,
    k: int = 9,
    base_seed: int = 9999,
) -> Dict[str, Any]:
    """Generate and score random anchor banks. Requires GPU."""
    import yaml
    from sklearn.metrics import cohen_kappa_score

    from baselines.common import BaselineExpManager
    from pace.llm_backend import LocalLlamaBackend, ScoringRequest
    from scripts.run_anchor_budget_experiment import (
        AnchorRecord,
        instruction_from_config,
        load_asap_split,
        safe_quadratic_qwk,
        score_boundary_metrics,
        score_items,
        token_len,
    )
    from scripts.bapr_repair import split_val_diag_sel
    import wise_aes

    results = {"mode": "random_sample", "prompts": {}}
    backend = None

    for prompt_id in prompts:
        print(f"\n{'='*70}")
        print(f"  Random Sampling for P{prompt_id} (k={k}, n_banks={n_banks})")
        print(f"{'='*70}")

        config = load_config_for_prompt(prompt_id)
        score_min = config["data"]["score_min"]
        score_max = config["data"]["score_max"]

        # Initialize LLM backend once
        if backend is None:
            wise_aes.EXP_MANAGER = BaselineExpManager(config)
            pace_cfg = config.get("pace", {})
            use_4bit = pace_cfg.get("load_in_4bit", False)
            backend = LocalLlamaBackend(
                config=config,
                model_path=pace_cfg.get("model_path", "models/Meta-Llama-3.1-8B-Instruct"),
                dtype=pace_cfg.get("dtype", "bfloat16"),
                load_in_4bit=use_4bit,
            )
            wise_aes.LOCAL_BACKEND = backend
            print(f"  [Model] Loaded {'4-bit NF4' if use_4bit else 'bfloat16'}")

        # Load data split (fold 0, matching formal runs)
        train, val, test = load_asap_split(config, fold=0)
        val_diag, val_sel, split_meta = split_val_diag_sel(val, score_min, score_max, diag_ratio=0.5)

        instruction = instruction_from_config(config)

        print(f"  Train: {len(train)}, Val_sel: {len(val_sel)}, Val_diag: {len(val_diag)}, Test: {len(test)}")
        print(f"  Score range: [{score_min}, {score_max}]")
        print()

        bank_results = []
        rng = random.Random(base_seed + prompt_id)

        for i in range(n_banks):
            anchors_raw = generate_random_anchor_bank(
                train, k, score_min, score_max, rng, ensure_coverage=True,
            )
            anchors = [
                AnchorRecord(
                    essay_id=int(a["essay_id"]),
                    gold_score=int(a["domain1_score"]),
                    prompt_id=prompt_id,
                    token_length=token_len(a["essay_text"]),
                    source_split="train",
                    selection_score=0.0,
                    selection_reason="random_sample",
                    essay_text=a["essay_text"],
                )
                for a in anchors_raw
            ]
            anchor_scores = sorted(set(a.gold_score for a in anchors))
            n_levels = len(anchor_scores)

            rows, usage = score_items(
                backend, val_sel, instruction, anchors, score_min, score_max,
            )
            y_true = [r["gold_score"] for r in rows]
            y_pred = [r["pred_score"] for r in rows]
            qwk = safe_quadratic_qwk(y_true, y_pred)
            metrics = score_boundary_metrics(y_true, y_pred, score_min, score_max)

            bank_results.append({
                "bank_idx": i,
                "anchor_ids": [a.essay_id for a in anchors],
                "anchor_scores": [a.gold_score for a in anchors],
                "n_score_levels_covered": n_levels,
                "val_sel_qwk": qwk,
                "val_sel_mae": metrics["mae"],
                "val_sel_sci": metrics["score_compression_index"],
                "val_sel_range_cov": metrics["range_coverage"],
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
            })

            status = f"  Bank {i+1:>3}/{n_banks}: QWK={qwk:.3f}  MAE={metrics['mae']:.3f}  "
            status += f"levels={n_levels}  scores={anchor_scores}"
            print(status)

        # Summary for this prompt
        qwks = [b["val_sel_qwk"] for b in bank_results]
        print(f"\n  P{prompt_id} Random Bank Summary:")
        print(f"    Mean QWK:   {np.mean(qwks):.3f}")
        print(f"    Std QWK:    {np.std(qwks):.3f}")
        print(f"    Min QWK:    {min(qwks):.3f}")
        print(f"    Max QWK:    {max(qwks):.3f}")
        print(f"    Median QWK: {np.median(qwks):.3f}")
        print(f"    P90 QWK:    {np.percentile(qwks, 90):.3f}")

        results["prompts"][prompt_id] = {
            "n_banks": n_banks,
            "k": k,
            "score_range": [score_min, score_max],
            "train_size": len(train),
            "val_sel_size": len(val_sel),
            "banks": bank_results,
            "summary": {
                "mean_qwk": float(np.mean(qwks)),
                "std_qwk": float(np.std(qwks)),
                "min_qwk": float(min(qwks)),
                "max_qwk": float(max(qwks)),
                "median_qwk": float(np.median(qwks)),
                "p90_qwk": float(np.percentile(qwks, 90)),
                "p95_qwk": float(np.percentile(qwks, 95)),
            },
        }

    results["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return results


# ---------------------------------------------------------------------------
# Comparison report
# ---------------------------------------------------------------------------

def comparison_report(offline_results: Dict, random_results: Dict) -> None:
    """Print comparison between existing pool oracle and random sampling."""
    if not offline_results or not random_results:
        return

    print()
    print("=" * 90)
    print("  Validation Oracle Ceiling Comparison: Existing Pool vs Random Sampling")
    print("=" * 90)

    offline_by_prompt = {r["prompt"]: r for r in offline_results.get("prompts", [])}

    fmt = "{:<6} {:>12} {:>12} {:>12} {:>12} {:>12} {:>12}"
    print(fmt.format("Prompt", "APRC Sel", "k9 Oracle", "Rnd Mean", "Rnd P90", "Rnd Max", "Headroom"))
    print("-" * 84)

    for prompt_id, rnd in sorted(random_results.get("prompts", {}).items()):
        off = offline_by_prompt.get(int(prompt_id), {})
        aprc = off.get("avg_aprc_sel_qwk", 0)
        k9_oracle = off.get("avg_k9_oracle_qwk", 0)
        rnd_mean = rnd["summary"]["mean_qwk"]
        rnd_p90 = rnd["summary"]["p90_qwk"]
        rnd_max = rnd["summary"]["max_qwk"]
        headroom = rnd_max - k9_oracle
        print(fmt.format(
            f"P{prompt_id}",
            f"{aprc:.3f}",
            f"{k9_oracle:.3f}",
            f"{rnd_mean:.3f}",
            f"{rnd_p90:.3f}",
            f"{rnd_max:.3f}",
            f"{headroom:+.3f}",
        ))

    print()
    print("Interpretation:")
    print("  - If Rnd Max > k9 Oracle on V_sel: random exploration can find better validation candidates.")
    print("  - If Rnd P90 > APRC Sel on V_sel: even modest search yields a strong validation signal.")
    print("  - If Rnd Mean <= APRC Sel on V_sel: current methods are above average, so targeted search is needed.")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 0: validation-oracle ceiling analysis for ICAR")
    parser.add_argument("--mode", choices=["offline", "random_sample", "both"], default="offline")
    parser.add_argument("--prompts", nargs="+", type=int, default=[2, 4, 7],
                        help="Target prompts for random sampling")
    parser.add_argument("--n-banks", type=int, default=30,
                        help="Number of random anchor banks per prompt")
    parser.add_argument("--k", type=int, default=9, help="Anchor budget")
    parser.add_argument("--seed", type=int, default=9999, help="Base random seed")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    if args.output is None:
        out_dir = REPO_ROOT / "logs" / "phase0_oracle_ceiling"
        out_dir.mkdir(parents=True, exist_ok=True)
        args.output = out_dir / f"phase0_{args.mode}_{time.strftime('%Y%m%d_%H%M%S')}.json"

    offline_results = {}
    random_results = {}

    if args.mode in ("offline", "both"):
        offline_results = offline_analysis()

    if args.mode in ("random_sample", "both"):
        random_results = random_sample_analysis(
            prompts=args.prompts,
            n_banks=args.n_banks,
            k=args.k,
            base_seed=args.seed,
        )

    if args.mode == "both" and offline_results and random_results:
        comparison_report(offline_results, random_results)

    payload = {
        "phase": "phase0_oracle_ceiling",
        "oracle_metric": "val_sel_qwk",
        "test_labels_used": False,
        "args": vars(args),
        "offline": offline_results,
        "random_sample": random_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Results saved to: {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
