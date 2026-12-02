"""Prepare example CVM inputs from locally downloaded corpora.

The examples use deterministic fold-0 selection. Replaying the paper requires
the original anchor and test selections and the original scoring configuration.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from scripts.analysis.validate_icar_design import PROMPT_SCORE_RANGES, load_fold0_split
from scripts.prepare_persuade2 import COMPAT_FILENAME


def write_config(directory, score_range):
    directory.mkdir(parents=True, exist_ok=True)
    low, high = score_range
    config = {
        "data": {"score_min": low, "score_max": high},
        "llm": {"temperature_scoring": 0.0},
    }
    (directory / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def prepare_asap(directory, prompt, anchor_count):
    train, _, test = load_fold0_split(prompt)
    if len(train) < anchor_count or not test:
        raise ValueError(f"ASAP P{prompt} has too few essays in fold 0")
    write_config(directory, PROMPT_SCORE_RANGES[prompt])
    anchors = {"candidate_id": "example_fold0", "anchor_ids": [
        row["essay_id"] for row in train[:anchor_count]
    ]}
    (directory / "anchors.jsonl").write_text(json.dumps(anchors) + "\n", encoding="utf-8")
    print(f"ASAP P{prompt}: {anchor_count} anchors in {directory}")


def prepare_persuade(directory, processed, anchor_count, test_count):
    essays = pd.read_csv(processed / COMPAT_FILENAME, sep="\t", encoding="latin-1")
    essays = essays.set_index("essay_id", verify_integrity=True)
    prompts = pd.read_csv(processed / "prompt_map.csv")
    result = {}
    for prompt in prompts.loc[prompts["task"].str.casefold() == "independent"].itertuples(index=False):
        manifest_path = processed / "splits" / f"prompt_{prompt.essay_set:02d}_fold0.json"
        split = json.loads(manifest_path.read_text(encoding="utf-8"))
        anchor_ids, test_ids = split["train_ids"][:anchor_count], split["test_ids"][:test_count]
        if len(anchor_ids) != anchor_count or not test_ids or set(anchor_ids) & set(test_ids):
            raise ValueError(f"Invalid fold-0 example split for {prompt.prompt_name}")
        def records(ids):
            rows = essays.loc[ids, ["essay", "domain1_score"]].reset_index()
            return rows.rename(columns={"essay": "essay_text"}).to_dict(orient="records")
        result[prompt.prompt_name] = {"anchors": records(anchor_ids), "test": records(test_ids)}
    if not result:
        raise ValueError("No independent prompts found in the processed PERSUADE dataset")
    write_config(directory, (1, 6))
    # The probe uses the candidate's location to find config.yaml. It reads
    # the actual PERSUADE anchors from the prompt banks below.
    (directory / "anchors.jsonl").write_text('{"candidate_id":"example_fold0"}\n', encoding="utf-8")
    (directory / "prompt_banks.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"PERSUADE 2.0: {len(result)} independent prompts in {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asap-prompt", type=int, choices=range(1, 9), action="append", default=[])
    parser.add_argument("--persuade-dir", type=Path, help="Output directory from prepare_persuade2")
    parser.add_argument("--out-dir", type=Path, default=Path("data/cvm_inputs"))
    parser.add_argument("--anchors", type=int, default=9)
    parser.add_argument("--persuade-test", type=int, default=60)
    args = parser.parse_args()
    if not args.asap_prompt and args.persuade_dir is None:
        parser.error("specify --asap-prompt, --persuade-dir, or both")
    if args.anchors < 1 or args.persuade_test < 1:
        parser.error("anchor and test counts must be positive")
    for prompt in args.asap_prompt:
        prepare_asap(args.out_dir / "asap" / f"p{prompt}", prompt, args.anchors)
    if args.persuade_dir is not None:
        prepare_persuade(args.out_dir / "persuade", args.persuade_dir, args.anchors, args.persuade_test)


if __name__ == "__main__":
    main()
