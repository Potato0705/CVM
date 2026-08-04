"""Prepare PERSUADE 2.0 for the current WISE-AES data contract.

The runtime code in this repo expects an ASAP-style TSV with at least:

- essay_id: integer id
- essay_set: integer prompt id
- essay: essay text
- domain1_score: integer holistic score

PERSUADE uses hexadecimal essay ids and different column names. This script
creates a Latin-1, ASAP-compatible TSV plus prompt metadata and deterministic
fold manifests, so existing configs can point ``data.asap_path`` at the
processed file without changing the model code path.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split


REQUIRED_COLUMNS = {
    "essay_id_comp",
    "full_text",
    "holistic_essay_score",
    "prompt_name",
    "task",
}

RAW_DEFAULT = Path("data/raw/persuade_2.0/persuade_2.0_human_scores_demo_id_github.csv")
OUT_DEFAULT = Path("data/processed/persuade_2.0")
COMPAT_FILENAME = "persuade_2.0_asap_compat.tsv"
SCORE_MIN = 1
SCORE_MAX = 6
ESSAY_ID_BASE = 2_000_000

TEXT_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
        "\u2026": "...",
    }
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _normalise_latin1(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFKC", text).translate(TEXT_TRANSLATION)
    text = "".join(ch if ch in "\n\t" or ord(ch) >= 32 else " " for ch in text)
    # Existing readers use encoding="latin-1". Keep the processed file in that
    # encoding and make unsupported characters explicit replacement marks.
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _score_band_label(score: int, score_min: int = SCORE_MIN, score_max: int = SCORE_MAX) -> str:
    low_max = math.floor(score_min + (score_max - score_min) / 3.0)
    high_min = math.ceil(score_min + 2.0 * (score_max - score_min) / 3.0)
    if score <= low_max:
        return "low"
    if score >= high_min:
        return "high"
    return "mid"


def _id_list_hash(ids: Iterable[int]) -> str:
    return hashlib.md5(",".join(map(str, ids)).encode("utf-8")).hexdigest()[:16]


def _score_counts(rows: pd.DataFrame) -> Dict[str, int]:
    counts = {str(s): 0 for s in range(SCORE_MIN, SCORE_MAX + 1)}
    observed = rows["domain1_score"].value_counts().to_dict()
    for score, n in observed.items():
        counts[str(int(score))] = int(n)
    return counts


def _band_counts(rows: pd.DataFrame) -> Dict[str, int]:
    counts = {"low": 0, "mid": 0, "high": 0}
    for score in rows["domain1_score"].astype(int):
        counts[_score_band_label(int(score))] += 1
    return counts


def _prompt_map(clean: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        clean.groupby(["prompt_name", "task"], dropna=False)
        .agg(
            n_essays=("prompt_name", "size"),
            score_min=("holistic_essay_score", "min"),
            score_max=("holistic_essay_score", "max"),
            mean_score=("holistic_essay_score", "mean"),
            median_word_count=("word_count", "median"),
        )
        .reset_index()
        .sort_values(["n_essays", "prompt_name"], ascending=[False, True])
        .reset_index(drop=True)
    )
    grouped.insert(0, "essay_set", range(1, len(grouped) + 1))
    return grouped


def _clean_raw(raw: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, int]]:
    missing = sorted(REQUIRED_COLUMNS - set(raw.columns))
    if missing:
        raise ValueError(f"Missing required PERSUADE columns: {missing}")

    clean = raw.copy()
    before = len(clean)
    clean["full_text"] = clean["full_text"].map(_normalise_latin1)
    clean["prompt_name"] = clean["prompt_name"].map(_normalise_latin1)
    clean["task"] = clean["task"].map(_normalise_latin1)
    if "assignment" in clean.columns:
        clean["assignment"] = clean["assignment"].map(_normalise_latin1)
    if "source_text" in clean.columns:
        clean["source_text"] = clean["source_text"].map(_normalise_latin1)

    clean = clean[clean["full_text"].str.strip().astype(bool)].copy()
    after_nonempty = len(clean)
    clean["holistic_essay_score"] = pd.to_numeric(clean["holistic_essay_score"], errors="coerce")
    clean = clean[clean["holistic_essay_score"].between(SCORE_MIN, SCORE_MAX)].copy()
    clean["holistic_essay_score"] = clean["holistic_essay_score"].astype(int)
    after_scores = len(clean)
    clean = clean[clean["prompt_name"].str.strip().astype(bool)].copy()
    after_prompt = len(clean)
    clean = clean.reset_index(drop=False).rename(columns={"index": "source_row"})

    dropped = {
        "raw_rows": int(before),
        "dropped_empty_text": int(before - after_nonempty),
        "dropped_invalid_score": int(after_nonempty - after_scores),
        "dropped_missing_prompt": int(after_scores - after_prompt),
        "clean_rows": int(after_prompt),
    }
    return clean, dropped


def _build_compat(clean: pd.DataFrame, prompt_map: pd.DataFrame) -> pd.DataFrame:
    prompt_to_id = {
        (str(row.prompt_name), str(row.task)): int(row.essay_set)
        for row in prompt_map.itertuples(index=False)
    }
    compat = pd.DataFrame(
        {
            "essay_id": [ESSAY_ID_BASE + i + 1 for i in range(len(clean))],
            "essay_set": [
                prompt_to_id[(str(row.prompt_name), str(row.task))]
                for row in clean.itertuples(index=False)
            ],
            "essay": clean["full_text"].astype(str),
            "domain1_score": clean["holistic_essay_score"].astype(int),
            "persuade_id": clean["essay_id_comp"].astype(str),
            "prompt_name": clean["prompt_name"].astype(str),
            "task": clean["task"].astype(str),
            "word_count": clean.get("word_count", pd.Series([None] * len(clean))).fillna("").astype(str),
            "source_row": clean["source_row"].astype(int),
        }
    )
    if compat["essay_id"].duplicated().any():
        raise RuntimeError("Generated essay_id values are not unique.")
    return compat


def _write_prompt_metadata(clean: pd.DataFrame, prompt_map: pd.DataFrame, out_dir: Path) -> None:
    metadata: List[Dict[str, Any]] = []
    for row in prompt_map.itertuples(index=False):
        sub = clean[
            (clean["prompt_name"] == row.prompt_name)
            & (clean["task"] == row.task)
        ]
        assignment = ""
        if "assignment" in sub.columns:
            vals = [v for v in sub["assignment"].dropna().astype(str).unique() if v.strip()]
            assignment = vals[0] if vals else ""
        source_text = ""
        if "source_text" in sub.columns:
            vals = [v for v in sub["source_text"].dropna().astype(str).unique() if v.strip()]
            source_text = vals[0] if vals else ""
        metadata.append(
            {
                "essay_set": int(row.essay_set),
                "prompt_name": str(row.prompt_name),
                "task": str(row.task),
                "n_essays": int(row.n_essays),
                "score_min": int(row.score_min),
                "score_max": int(row.score_max),
                "assignment": assignment,
                "source_text": source_text,
            }
        )
    (out_dir / "prompt_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _split_rows(rows: pd.DataFrame, fold: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    labels = [_score_band_label(int(score)) for score in rows["domain1_score"]]
    try:
        folds = list(
            StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(rows, labels)
        )
    except Exception:
        folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(rows))
    train_val_idx, test_idx = folds[int(fold)]
    train_val = rows.iloc[train_val_idx].copy()
    test = rows.iloc[test_idx].copy()
    train_val_labels = [_score_band_label(int(score)) for score in train_val["domain1_score"]]
    try:
        train, val = train_test_split(
            train_val,
            test_size=0.2,
            stratify=train_val_labels,
            random_state=42 + int(fold),
        )
        return train.copy(), val.copy(), test
    except Exception:
        split = int(len(train_val) * 0.8)
        return train_val.iloc[:split].copy(), train_val.iloc[split:].copy(), test


def _write_split_manifests(compat: pd.DataFrame, out_dir: Path, folds: List[int]) -> pd.DataFrame:
    split_dir = out_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for essay_set in sorted(compat["essay_set"].unique()):
        prompt_rows = compat[compat["essay_set"] == essay_set].reset_index(drop=True)
        for fold in folds:
            train, val, test = _split_rows(prompt_rows, fold)
            train_ids = [int(x) for x in train["essay_id"].tolist()]
            val_ids = [int(x) for x in val["essay_id"].tolist()]
            test_ids = [int(x) for x in test["essay_id"].tolist()]
            manifest = {
                "dataset": "persuade_2.0",
                "asap_compat_path": str((out_dir / COMPAT_FILENAME).as_posix()),
                "essay_set": int(essay_set),
                "fold": int(fold),
                "splitter": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42) + stratified train_test_split(test_size=0.2, random_state=42+fold)",
                "score_min": SCORE_MIN,
                "score_max": SCORE_MAX,
                "train_ids": train_ids,
                "val_ids": val_ids,
                "test_ids": test_ids,
                "anchor_pool_ids": train_ids,
                "summary": {
                    "train_n": len(train_ids),
                    "val_n": len(val_ids),
                    "test_n": len(test_ids),
                    "train_ids_hash": _id_list_hash(train_ids),
                    "val_ids_hash": _id_list_hash(val_ids),
                    "test_ids_hash": _id_list_hash(test_ids),
                    "anchor_pool_ids_hash": _id_list_hash(train_ids),
                    "train_score_counts": _score_counts(train),
                    "val_score_counts": _score_counts(val),
                    "test_score_counts": _score_counts(test),
                    "train_band_counts": _band_counts(train),
                    "val_band_counts": _band_counts(val),
                    "test_band_counts": _band_counts(test),
                },
            }
            path = split_dir / f"prompt_{int(essay_set):02d}_fold{int(fold)}.json"
            path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            rows.append(
                {
                    "essay_set": int(essay_set),
                    "fold": int(fold),
                    "train_n": len(train_ids),
                    "val_n": len(val_ids),
                    "test_n": len(test_ids),
                    "train_ids_hash": manifest["summary"]["train_ids_hash"],
                    "val_ids_hash": manifest["summary"]["val_ids_hash"],
                    "test_ids_hash": manifest["summary"]["test_ids_hash"],
                    "train_score_counts": json.dumps(manifest["summary"]["train_score_counts"]),
                    "val_score_counts": json.dumps(manifest["summary"]["val_score_counts"]),
                    "test_score_counts": json.dumps(manifest["summary"]["test_score_counts"]),
                    "manifest_path": str(path.as_posix()),
                }
            )
    return pd.DataFrame(rows)


def _write_config_snippets(prompt_map: pd.DataFrame, out_dir: Path) -> None:
    snippet_dir = out_dir / "config_snippets"
    snippet_dir.mkdir(parents=True, exist_ok=True)
    rel_path = f"{out_dir.as_posix()}/{COMPAT_FILENAME}"
    for row in prompt_map.itertuples(index=False):
        text = (
            "# Merge this data block into an existing WISE-AES config.\n"
            "data:\n"
            f"  asap_path: \"{rel_path}\"\n"
            f"  essay_set: {int(row.essay_set)}\n"
            "  score_min: 1\n"
            "  score_max: 6\n"
            "  dataset_name: \"persuade_2.0\"\n"
            f"  prompt_name: {json.dumps(str(row.prompt_name))}\n"
            f"  task: {json.dumps(str(row.task))}\n"
        )
        (snippet_dir / f"persuade2_prompt_{int(row.essay_set):02d}.yaml").write_text(
            text,
            encoding="utf-8",
        )


def prepare(raw_path: Path, out_dir: Path, folds: List[int], top_k: int) -> Dict[str, Any]:
    raw = pd.read_csv(raw_path)
    clean, dropped = _clean_raw(raw)
    prompt_map = _prompt_map(clean)
    compat = _build_compat(clean, prompt_map)

    out_dir.mkdir(parents=True, exist_ok=True)
    compat_path = out_dir / COMPAT_FILENAME
    prompt_map_path = out_dir / "prompt_map.csv"
    split_summary_path = out_dir / "split_summary.csv"
    selected_path = out_dir / "selected_prompt_candidates.csv"
    summary_path = out_dir / "summary.json"

    compat.to_csv(
        compat_path,
        sep="\t",
        index=False,
        encoding="latin-1",
        quoting=csv.QUOTE_MINIMAL,
        lineterminator="\n",
    )
    prompt_map.to_csv(prompt_map_path, index=False, encoding="utf-8")
    _write_prompt_metadata(clean, prompt_map, out_dir)
    split_summary = _write_split_manifests(compat, out_dir, folds)
    split_summary.to_csv(split_summary_path, index=False, encoding="utf-8")
    prompt_map.head(int(top_k)).to_csv(selected_path, index=False, encoding="utf-8")
    _write_config_snippets(prompt_map, out_dir)

    summary = {
        "dataset": "persuade_2.0",
        "raw_path": str(raw_path.as_posix()),
        "output_dir": str(out_dir.as_posix()),
        "compat_tsv": str(compat_path.as_posix()),
        "prompt_map": str(prompt_map_path.as_posix()),
        "prompt_metadata": str((out_dir / "prompt_metadata.json").as_posix()),
        "split_summary": str(split_summary_path.as_posix()),
        "selected_prompt_candidates": str(selected_path.as_posix()),
        "score_min": SCORE_MIN,
        "score_max": SCORE_MAX,
        "prompt_count": int(prompt_map["essay_set"].nunique()),
        "task_count": int(clean["task"].nunique()),
        "duplicate_original_persuade_ids": int(clean["essay_id_comp"].duplicated().sum()),
        "generated_essay_ids_unique": bool(not compat["essay_id"].duplicated().any()),
        "dropped": dropped,
        "compat_sha256": _sha256(compat_path),
        "prompt_map_sha256": _sha256(prompt_map_path),
        "folds": [int(f) for f in folds],
        "top_prompt_candidates": prompt_map.head(int(top_k)).to_dict(orient="records"),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    read_back = pd.read_csv(compat_path, sep="\t", encoding="latin-1")
    expected = {"essay_id", "essay_set", "essay", "domain1_score"}
    if expected - set(read_back.columns):
        raise RuntimeError(f"Read-back compatibility check failed: missing {expected - set(read_back.columns)}")
    if len(read_back) != len(compat):
        raise RuntimeError(f"Read-back row mismatch: {len(read_back)} != {len(compat)}")
    if not read_back["domain1_score"].between(SCORE_MIN, SCORE_MAX).all():
        raise RuntimeError("Read-back score range check failed.")

    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-path", type=Path, default=RAW_DEFAULT)
    p.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    p.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=[0],
        help="Fold manifests to generate. Default: fold0 only.",
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of largest prompts to write to selected_prompt_candidates.csv.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    summary = prepare(args.raw_path, args.out_dir, args.folds, args.top_k)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
