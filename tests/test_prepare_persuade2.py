import json
from pathlib import Path

import pandas as pd

from pace.datasets.asap import load_asap_from_config, split_train_val_test_for_fold
from scripts.prepare_persuade2 import COMPAT_FILENAME, prepare


def test_prepare_persuade2_outputs_asap_compatible_files(tmp_path: Path) -> None:
    raw_path = tmp_path / "persuade_raw.csv"
    out_dir = tmp_path / "processed"
    rows = []
    for i in range(15):
        rows.append(
            {
                "essay_id_comp": f"HEX{i:04X}",
                "full_text": f"Student essay {i} with curly quote \u201cok\u201d and dash \u2014 text.",
                "holistic_essay_score": (i % 6) + 1,
                "word_count": 50 + i,
                "prompt_name": "Prompt A",
                "task": "Independent",
                "assignment": "Write an argumentative essay.",
                "source_text": "",
            }
        )
    pd.DataFrame(rows).to_csv(raw_path, index=False)

    summary = prepare(raw_path, out_dir, folds=[0], top_k=1)

    compat_path = out_dir / COMPAT_FILENAME
    compat = pd.read_csv(compat_path, sep="\t", encoding="latin-1")
    assert {"essay_id", "essay_set", "essay", "domain1_score"}.issubset(compat.columns)
    assert len(compat) == 15
    assert compat["essay_id"].is_unique
    assert compat["domain1_score"].between(1, 6).all()
    assert set(compat["essay_set"]) == {1}

    manifest_path = out_dir / "splits" / "prompt_01_fold0.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_ids = set(manifest["train_ids"])
    val_ids = set(manifest["val_ids"])
    test_ids = set(manifest["test_ids"])
    assert train_ids
    assert val_ids
    assert test_ids
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert train_ids | val_ids | test_ids == set(compat["essay_id"])

    assert summary["generated_essay_ids_unique"] is True
    assert summary["dropped"]["clean_rows"] == 15

    records = load_asap_from_config(
        {
            "data": {
                "asap_path": str(compat_path),
                "essay_set": 1,
                "score_min": 1,
                "score_max": 6,
            }
        }
    )
    assert len(records) == 15
    assert records[0]["essay_id"] == compat.iloc[0]["essay_id"]
    assert records[0]["essay_text"] == compat.iloc[0]["essay"]
    assert records[0]["domain1_score"] == int(compat.iloc[0]["domain1_score"])
    assert records[0]["meta"] == {"essay_set": 1}

    train, val, test = split_train_val_test_for_fold(records, fold_idx=0)
    assert train
    assert val
    assert test
    assert len(train) + len(val) + len(test) == len(records)
