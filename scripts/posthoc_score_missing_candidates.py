"""Posthoc scoring for ablation candidates that were not selected in the original run.

Runs LLM scoring for 3 missing test evaluations needed to complete the ablation table:
  1. p7_seed42 / scale_ladder_k9          (APRC backbone selection without OAG)
  2. p1_seed42 / oag_weighted_local_k9    (naive top selection)
  3. p2_seed42 / density_scale_ladder_compact320_k9 (naive top selection)

Outputs per-job posthoc_predictions.csv and posthoc_test_qwk.json in each candidate dir.

Speed optimisation: monkey-patches LocalLlamaBackend._generate to skip
output_hidden_states=True (not needed for score extraction).  This reduces
per-essay wall time from ~90 s to ~6-10 s on CPU-only inference.

Crash-safety: each scored essay is appended to a partial CSV immediately so
that a subsequent run can resume from where it left off.
"""

import csv
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

# Force offline mode so transformers uses local model files without HF network access
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# Change to project root so that relative data/config paths resolve correctly
_PROJECT_ROOT = Path(__file__).parent.parent
os.chdir(_PROJECT_ROOT)

sys.path.insert(0, str(Path(__file__).parent))
from run_anchor_budget_experiment import (
    AnchorRecord,
    LocalLlamaBackend,
    ScoringRequest,
    load_asap_split,
    load_config,
    metrics_from_scored_rows,
    score_items,
    write_csv,
)

BASE = Path(__file__).parent.parent / "logs/anchor_budget_aprc_ablation/table2_aprc_ablation_20260524_srv48573"
MODEL_PATH = str(Path(__file__).parent.parent / "models" / "Meta-Llama-3.1-8B-Instruct")

_ROOT = Path(__file__).parent.parent  # wise-aes/

JOBS = [
    {
        "run": "p7_seed42",
        "candidate_id": "scale_ladder_k9",
        "config": str(_ROOT / "configs/anchor_budget_aprc_ablation_p7_seed42.yaml"),
        "label": "APRC backbone (no OAG) - P7/seed42",
    },
    {
        "run": "p1_seed42",
        "candidate_id": "oag_weighted_local_anchor_only_k9",
        "config": str(_ROOT / "configs/anchor_budget_aprc_ablation_p1_seed42.yaml"),
        "label": "Naive top selection - P1/seed42",
    },
    {
        "run": "p2_seed42",
        "candidate_id": "density_scale_ladder_compact320_k9",
        "config": str(_ROOT / "configs/anchor_budget_aprc_ablation_p2_seed42.yaml"),
        "label": "Naive top selection - P2/seed42",
    },
]


# ---------------------------------------------------------------------------
# Fast _generate patch: disables output_hidden_states for scoring-only runs.
# The hidden tensor is never used by score_items (only y_raw matters), so we
# return a zero placeholder.  This avoids storing 33 × n_generated hidden
# states per essay, cutting VRAM and wall time by ~10-20×.
# ---------------------------------------------------------------------------

def _fast_generate(
    self,
    chat_prompt: str,
    max_new_tokens: Optional[int] = None,
) -> Tuple[str, "torch.Tensor"]:
    import torch  # local import so the patch is lazily bound
    inputs = self.tokenizer(chat_prompt, return_tensors="pt").to(self.device)
    generation_tokens = int(max_new_tokens or self.max_new_tokens)
    with torch.no_grad():
        out = self.model.generate(
            **inputs,
            max_new_tokens=generation_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            # output_hidden_states intentionally omitted (defaults to False)
            pad_token_id=self.tokenizer.pad_token_id,
        )
    generated_ids = out[0][inputs["input_ids"].shape[1]:]
    response_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
    dummy_hidden = torch.zeros(self.hidden_dim, dtype=torch.float32)
    return response_text, dummy_hidden


def patch_backend_for_speed(backend: LocalLlamaBackend) -> None:
    """Replace _generate with the fast (no hidden states) version."""
    backend._generate = types.MethodType(_fast_generate, backend)
    print("[patch] _generate patched: output_hidden_states disabled for speed.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_anchors_from_trace(trace_path: Path) -> List[AnchorRecord]:
    rows = [json.loads(l) for l in trace_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [
        AnchorRecord(
            essay_id=int(r["essay_id"]),
            gold_score=int(r["gold_score"]),
            prompt_id=int(r["prompt_id"]),
            token_length=int(r["token_length"]),
            source_split=str(r["source_split"]),
            selection_score=float(r.get("selection_score", 1.0)),
            selection_reason=str(r.get("selection_reason", "")),
            essay_text=str(r["essay_text"]),
            graph_role=r.get("graph_role"),
            graph_target_score=r.get("graph_target_score"),
            graph_edge_id=r.get("graph_edge_id"),
            graph_unreliability_score=r.get("graph_unreliability_score"),
        )
        for r in rows
    ]


def load_partial_results(partial_path: Path) -> Dict[int, Dict]:
    """Load already-scored essays from a partial CSV (essay_id → row)."""
    if not partial_path.exists():
        return {}
    done: Dict[int, Dict] = {}
    with open(partial_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            done[int(row["essay_id"])] = row
    return done


def append_row_to_partial(partial_path: Path, row: Dict[str, Any]) -> None:
    """Append a single scored row to the partial CSV (creates header if needed)."""
    write_header = not partial_path.exists()
    with open(partial_path, "a", newline="", encoding="utf-8") as f:
        fieldnames = ["essay_id", "gold_score", "pred_score", "raw_text",
                      "prompt_tokens", "completion_tokens"]
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def score_items_incremental(
    backend: LocalLlamaBackend,
    items: List[Dict],
    instruction: str,
    anchors: List[AnchorRecord],
    score_min: int,
    score_max: int,
    partial_path: Path,
    label: str,
) -> List[Dict[str, Any]]:
    """Score items, skipping already-done essays; append each result immediately."""
    import torch
    done = load_partial_results(partial_path)
    n_total = len(items)
    n_done = len(done)
    if n_done:
        print(f"  Resuming: {n_done}/{n_total} essays already scored.")

    prompt_anchors = [a.to_prompt_example() for a in anchors]
    rows: List[Dict[str, Any]] = list(done.values())

    for i, item in enumerate(items):
        eid = int(item["essay_id"])
        if eid in done:
            continue  # already scored in a previous run
        t_essay = time.time()
        result = backend.score(
            ScoringRequest(
                essay_id=eid,
                essay_text=item["essay_text"],
                instruction=instruction,
                static_exemplars=prompt_anchors,
                contrastive_anchors=[],
                score_min=score_min,
                score_max=score_max,
                dynamic_ex="(None)",
            )
        )
        elapsed_essay = time.time() - t_essay
        row = {
            "essay_id": eid,
            "gold_score": int(item["domain1_score"]),
            "pred_score": int(result.y_raw),
            "raw_text": result.raw_text,
            "prompt_tokens": int(result.meta.get("prompt_tokens", 0)),
            "completion_tokens": int(result.meta.get("completion_tokens", 0)),
        }
        append_row_to_partial(partial_path, row)
        rows.append(row)
        n_scored = len(rows)
        print(
            f"  [{label}] {n_scored}/{n_total}  essay={eid}  pred={row['pred_score']}  gold={row['gold_score']}  ({elapsed_essay:.1f}s)"
        )
        # Flush stdout so progress is visible in log
        sys.stdout.flush()

    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading model (4-bit quantization)...")
    dummy_cfg = {"llm": {"temperature_scoring": 0.0, "max_new_tokens_scoring": 192}}
    backend = LocalLlamaBackend(
        dummy_cfg,
        model_path=MODEL_PATH,
        load_in_4bit=True,
        device="cuda",
    )
    patch_backend_for_speed(backend)
    print("Model loaded and patched.\n")

    results = {}

    for job in JOBS:
        run_name = job["run"]
        cand_id = job["candidate_id"]
        label = job["label"]
        print(f"\n=== {label} ===")

        cand_dir = BASE / run_name / "oag_risk_controlled_k_anchor_k9" / "candidates" / cand_id
        out_path = cand_dir / "posthoc_test_qwk.json"
        pred_path = cand_dir / "posthoc_predictions.csv"
        partial_path = cand_dir / "posthoc_predictions_partial.csv"

        if out_path.exists():
            existing = json.loads(out_path.read_text())
            print(f"  Already done: test_qwk={existing['test_qwk']:.4f}")
            results[f"{run_name}/{cand_id}"] = existing
            continue

        cfg = load_config(Path(job["config"]))
        fold = int(cfg.get("data", {}).get("fold", 0))
        _, _, test = load_asap_split(cfg, fold)
        score_min = int(cfg["data"]["score_min"])
        score_max = int(cfg["data"]["score_max"])

        instruction = (cand_dir / "candidate_instruction.txt").read_text(encoding="utf-8")
        anchors = build_anchors_from_trace(cand_dir / "anchor_selection_trace.jsonl")
        print(f"  Anchors: {len(anchors)}, test essays: {len(test)}, score range: [{score_min}, {score_max}]")

        t0 = time.time()
        test_rows = score_items_incremental(
            backend, test, instruction, anchors, score_min, score_max,
            partial_path=partial_path,
            label=f"{run_name}/{cand_id}",
        )
        elapsed = time.time() - t0

        # Sort by essay_id for deterministic output
        test_rows.sort(key=lambda r: int(r["essay_id"]))
        test_metrics = metrics_from_scored_rows(test_rows, score_min, score_max)

        # Write final prediction CSV (same schema as original predictions.csv)
        pred_out = [{"split": "test", **r} for r in test_rows]
        write_csv(pred_path, pred_out)
        # Clean up partial file now that we have the final CSV
        if partial_path.exists():
            partial_path.unlink()

        result = {
            "run": run_name,
            "candidate_id": cand_id,
            "label": label,
            "test_qwk": float(test_metrics.get("qwk", float("nan"))),
            "test_mae": float(test_metrics.get("mae", float("nan"))),
            "test_high_recall": float(test_metrics.get("high_recall", float("nan"))),
            "n_test": len(test_rows),
            "elapsed_s": round(elapsed, 1),
        }
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"  DONE  test_qwk={result['test_qwk']:.4f}  mae={result['test_mae']:.4f}  ({elapsed:.0f}s)")
        results[f"{run_name}/{cand_id}"] = result

    print("\n=== Summary ===")
    for key, r in results.items():
        print(f"  {key}: test_qwk={r['test_qwk']:.4f}, mae={r['test_mae']:.4f}")


if __name__ == "__main__":
    main()
