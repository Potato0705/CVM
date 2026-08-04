import csv
import json
from pathlib import Path

from scripts.analysis import summarize_oag_rc_gates as summary
from scripts.analysis import analyze_aprc_oag_replay as aprc_replay
from scripts.analysis import compare_rc_oag_contribution as contribution
from scripts.analysis import find_oag_rc_naive_disagreements as disagreements
from scripts.analysis import score_oag_rc_candidates_posthoc as candidate_posthoc
from scripts.analysis import verify_oag_rc_rejected_candidate_posthoc as posthoc
from scripts import analyze_aprc_readiness as readiness


def _write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_oag_rc_gate_summary_detects_oag_family_selection(tmp_path):
    exp_dir = tmp_path / "p1" / "oag_risk_controlled_k_anchor_k9"
    exp_dir.mkdir(parents=True)
    (exp_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "oag_rc_selected_candidate_id": "oag_static_score_coverage_k9",
                "oag_rc_selected_reason": "parent_selected_by_objective",
                "oag_rc_parent_candidate_id": "oag_static_score_coverage_k9",
                "oag_rc_parent_selection_reason": "dynamic_same_budget_parent",
                "test_qwk": 0.51,
                "val_sel_qwk": 0.44,
                "val_diag_qwk": 0.41,
                "high_recall": 0.2,
                "SCI": 0.9,
                "range_coverage": 0.7,
                "score_TV": 0.3,
                "tokens": 123,
            }
        ),
        encoding="utf-8",
    )
    _write_csv(
        exp_dir / "oag_rc_selection.csv",
        [
            {
                "candidate_id": "retrieval_k9",
                "candidate_family": "retrieval_backbone",
                "oag_rc_objective": "0.3",
                "val_sel_qwk": "0.31",
                "val_diag_qwk": "0.29",
                "anchor_count": "9",
            },
            {
                "candidate_id": "oag_static_score_coverage_k9",
                "candidate_family": "ordinal_boundary_budget",
                "oag_rc_objective": "0.4",
                "val_sel_qwk": "0.44",
                "val_diag_qwk": "0.41",
                "anchor_count": "9",
            },
        ],
    )

    gate_row, family_rows = summary.summarize_run(exp_dir)

    assert gate_row["prompt"] == "P1"
    assert gate_row["selected_candidate"] == "oag_static_score_coverage_k9"
    assert gate_row["selected_is_oag_family"] is True
    assert any(row["candidate_family"] == "ordinal_boundary_budget" for row in family_rows)


def test_oag_rc_analysis_writes_expected_outputs(tmp_path):
    root = tmp_path / "runs"
    exp_dir = root / "p2" / "oag_risk_controlled_k_anchor_k9"
    exp_dir.mkdir(parents=True)
    (exp_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "oag_rc_selected_candidate_id": "retrieval_k9",
                "oag_rc_parent_candidate_id": "retrieval_k9",
                "test_qwk": 0.59,
                "val_sel_qwk": 0.52,
                "val_diag_qwk": 0.35,
            }
        ),
        encoding="utf-8",
    )
    _write_csv(
        exp_dir / "oag_rc_selection.csv",
        [
            {
                "candidate_id": "retrieval_k9",
                "candidate_family": "retrieval_backbone",
                "oag_rc_objective": "0.5",
                "val_sel_qwk": "0.52",
                "val_diag_qwk": "0.35",
                "anchor_count": "9",
            }
        ],
    )
    out_dir = tmp_path / "analysis"

    assert summary.main(["--run-dir", str(root), "--output-dir", str(out_dir)]) == 0

    assert (out_dir / "oag_rc_gate_summary.csv").exists()
    assert (out_dir / "oag_rc_candidate_family_summary.csv").exists()
    assert (out_dir / "oag_rc_selection_risk_report.md").exists()


def test_infer_prompt_label_reads_config_then_directory_pattern(tmp_path):
    exp_dir = tmp_path / "rc_oag_lean_p7_seed43" / "oag_risk_controlled_k_anchor_k9"
    exp_dir.mkdir(parents=True)

    assert summary.infer_prompt_label(exp_dir) == "P7"

    (exp_dir.parent / "config.yaml").write_text("data:\n  essay_set: 2\n", encoding="utf-8")
    assert summary.infer_prompt_label(exp_dir) == "P2"


def test_rc_oag_contribution_replay_compares_with_and_without_oag(tmp_path):
    root = tmp_path / "runs"
    exp_dir = root / "p7_seed42" / "oag_risk_controlled_k_anchor_k9"
    exp_dir.mkdir(parents=True)
    (exp_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "oag_rc_selected_candidate_id": "oag_weighted_local_anchor_only_k9",
                "test_qwk": 0.48,
                "mae": 3.2,
                "high_recall": 0.2,
                "SCI": 0.7,
                "score_TV": 0.5,
            }
        ),
        encoding="utf-8",
    )
    (exp_dir / "config.yaml").write_text(
        """
data:
  score_min: 2
  score_max: 24
anchor_budget:
  oag_risk_controlled:
    dynamic_parent_enabled: true
    include_no_anchor_candidate: true
    diag_consistency_enabled: true
    max_diag_sel_qwk_gap: 0.3
""",
        encoding="utf-8",
    )
    _write_csv(
        exp_dir / "oag_rc_selection.csv",
        [
            {
                "candidate_id": "retrieval_k9",
                "candidate_family": "retrieval_backbone",
                "anchor_count": "9",
                "oag_rc_objective": "0.30",
                "val_sel_qwk": "0.35",
                "val_diag_qwk": "0.34",
                "bootstrap_qwk_lower": "0.25",
                "val_sel_mae": "4.0",
            },
            {
                "candidate_id": "oag_weighted_local_anchor_only_k9",
                "candidate_family": "ordinal_boundary_budget",
                "anchor_count": "9",
                "oag_rc_objective": "0.50",
                "val_sel_qwk": "0.50",
                "val_diag_qwk": "0.48",
                "bootstrap_qwk_lower": "0.45",
                "val_sel_mae": "3.0",
            },
        ],
    )
    out_dir = tmp_path / "analysis"

    assert contribution.main(["--run-dir", str(root), "--output-dir", str(out_dir)]) == 0

    rows = list(csv.DictReader((out_dir / "rc_oag_contribution_replay.csv").open(newline="", encoding="utf-8")))
    assert rows[0]["baseline_selected_candidate"] == "retrieval_k9"
    assert rows[0]["with_oag_selected_candidate"] == "oag_weighted_local_anchor_only_k9"
    assert rows[0]["with_oag_changes_decision"] == "True"
    assert (out_dir / "rc_oag_contribution_replay.md").exists()


def test_oag_rc_rejected_candidate_posthoc_marks_supported_guard(tmp_path):
    rc_dir = tmp_path / "p7_seed43" / "oag_risk_controlled_k_anchor_k9"
    rc_dir.mkdir(parents=True)
    (rc_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "oag_rc_selected_candidate_id": "retrieval_k9",
                "test_qwk": 0.42,
                "mae": 3.9,
                "high_recall": 0.16,
                "SCI": 0.56,
                "range_coverage": 0.35,
                "score_TV": 0.64,
            }
        ),
        encoding="utf-8",
    )
    (rc_dir / "oag_rc_selected_protocol.json").write_text(json.dumps({"candidate_id": "retrieval_k9"}), encoding="utf-8")
    _write_csv(
        rc_dir / "oag_rc_selection.csv",
        [
            {
                "candidate_id": "retrieval_k9",
                "candidate_family": "retrieval_backbone",
                "oag_rc_risk_certificate_pass": "True",
                "oag_rc_risk_reject_reasons": "[]",
                "val_sel_qwk": "0.38",
                "val_diag_qwk": "0.36",
                "val_sel_range_coverage": "0.35",
            },
            {
                "candidate_id": "oag_weighted_local_anchor_only_k9",
                "candidate_family": "ordinal_boundary_budget",
                "oag_rc_risk_certificate_pass": "False",
                "oag_rc_risk_reject_reasons": "[\"scale_range_coverage\"]",
                "val_sel_qwk": "0.62",
                "val_diag_qwk": "0.48",
                "val_sel_range_coverage": "0.26",
            },
        ],
    )
    posthoc_root = tmp_path / "posthoc"
    method_dir = posthoc_root / "ordinal_anchor_graph_k_anchor_k9"
    method_dir.mkdir(parents=True)
    (method_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "test_qwk": 0.31,
                "mae": 4.2,
                "high_recall": 0.05,
                "SCI": 0.40,
                "range_coverage": 0.20,
                "score_TV": 0.70,
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "analysis"

    assert posthoc.main(
        [
            "--rc-run-dir",
            str(rc_dir),
            "--posthoc-run-dir",
            str(posthoc_root),
            "--rejected-candidate-id",
            "oag_weighted_local_anchor_only_k9",
            "--output-dir",
            str(out_dir),
        ]
    ) == 0

    rows = list(csv.DictReader((out_dir / "oag_rc_rejected_candidate_posthoc.csv").open(newline="", encoding="utf-8")))
    rejected = next(row for row in rows if row["row_type"] == "risk_rejected_posthoc")
    assert rejected["risk_guard_supported_by_test"] == "True"
    assert float(rejected["posthoc_test_qwk_minus_rc_selected"]) < 0
    assert "RISK_GUARD_SUPPORTED" in (out_dir / "oag_rc_rejected_candidate_posthoc.md").read_text(encoding="utf-8")


def test_oag_rc_naive_disagreement_report_identifies_risk_rejected_winner(tmp_path):
    root = tmp_path / "runs"
    exp_dir = root / "p7_seed43" / "oag_risk_controlled_k_anchor_k9"
    exp_dir.mkdir(parents=True)
    (exp_dir / "run_summary.json").write_text(
        json.dumps({"oag_rc_selected_candidate_id": "retrieval_k9", "test_qwk": 0.42}),
        encoding="utf-8",
    )
    (exp_dir / "oag_rc_selected_protocol.json").write_text(json.dumps({"candidate_id": "retrieval_k9"}), encoding="utf-8")
    _write_csv(
        exp_dir / "oag_rc_selection.csv",
        [
            {
                "candidate_id": "retrieval_k9",
                "candidate_family": "retrieval_backbone",
                "val_sel_qwk": "0.36",
                "val_diag_qwk": "0.42",
                "oag_rc_risk_certificate_pass": "True",
                "oag_rc_risk_reject_reasons": "[]",
            },
            {
                "candidate_id": "oag_weighted_local_anchor_only_k9",
                "candidate_family": "ordinal_boundary_budget",
                "val_sel_qwk": "0.62",
                "val_diag_qwk": "0.48",
                "val_sel_range_coverage": "0.26",
                "oag_rc_risk_certificate_pass": "False",
                "oag_rc_risk_reject_reasons": "[\"scale_range_coverage\"]",
            },
        ],
    )
    out_dir = tmp_path / "analysis"

    assert disagreements.main(["--run-dir", str(root), "--output-dir", str(out_dir)]) == 0

    rows = list(csv.DictReader((out_dir / "oag_rc_naive_disagreements.csv").open(newline="", encoding="utf-8")))
    assert rows[0]["naive_val_sel_candidate"] == "oag_weighted_local_anchor_only_k9"
    assert rows[0]["naive_rejected_by_risk_certificate"] == "True"
    assert rows[0]["suggested_posthoc_method"] == "ordinal_anchor_graph_k_anchor"


def test_oag_rc_candidate_posthoc_scores_requested_candidates_with_fake_backend(tmp_path, monkeypatch):
    rc_dir = tmp_path / "p1_seed43" / "oag_risk_controlled_k_anchor_k9"
    candidate_dir = rc_dir / "candidates" / "retrieval_k9"
    candidate_dir.mkdir(parents=True)
    (rc_dir / "config.yaml").write_text(
        "data:\n  score_min: 2\n  score_max: 12\n  essay_set: 1\n",
        encoding="utf-8",
    )
    (rc_dir / "run_summary.json").write_text(
        json.dumps({"oag_rc_selected_candidate_id": "static_seed42_k9"}),
        encoding="utf-8",
    )
    (rc_dir / "oag_rc_selected_protocol.json").write_text(
        json.dumps(
            {
                "candidate_id": "static_seed42_k9",
                "split_hashes": {
                    "train_ids_hash": "train-a",
                    "val_ids_hash": "val-a",
                    "test_ids_hash": "test-a",
                    "anchor_pool_ids_hash": "anchor-a",
                },
            }
        ),
        encoding="utf-8",
    )
    _write_csv(
        rc_dir / "oag_rc_selection.csv",
        [
            {
                "candidate_id": "retrieval_k9",
                "candidate_family": "retrieval_backbone",
                "val_sel_qwk": "0.2",
                "val_diag_qwk": "0.1",
                "oag_rc_objective": "0.05",
                "oag_rc_risk_certificate_pass": "True",
                "oag_rc_risk_reject_reasons": "[]",
            }
        ],
    )
    (rc_dir / "oag_rc_candidates.jsonl").write_text(
        json.dumps(
            {
                "candidate_id": "retrieval_k9",
                "candidate_family": "retrieval_backbone",
                "anchor_method": "retrieval_k_anchor",
                "candidate_dir": str(candidate_dir),
                "anchor_ids": "[1]",
                "anchor_scores": "[8]",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (candidate_dir / "anchor_metrics.json").write_text(
        json.dumps(
            {
                "selected_anchors": [
                    {
                        "essay_id": 1,
                        "gold_score": 8,
                        "prompt_id": 1,
                        "token_length": 3,
                        "source_split": "train",
                        "selection_score": 1.0,
                        "selection_reason": "toy",
                        "essay_text": "anchor essay",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(candidate_posthoc, "load_config", lambda _path: {"data": {"score_min": 2, "score_max": 12, "essay_set": 1}, "fake_scoring": True})
    monkeypatch.setattr(
        candidate_posthoc,
        "load_asap_split",
        lambda _config, _fold: (
            [],
            [],
            [
                {"essay_id": 10, "essay_text": "test essay", "domain1_score": 8},
                {"essay_id": 11, "essay_text": "test essay 2", "domain1_score": 10},
            ],
        ),
    )
    monkeypatch.setattr(candidate_posthoc, "instruction_from_config", lambda _config: "Score.")

    def fake_score_items(_backend, items, _instruction, _anchors, _score_min, _score_max):
        return (
            [
                {"essay_id": item["essay_id"], "gold_score": item["domain1_score"], "pred_score": item["domain1_score"], "raw_text": ""}
                for item in items
            ],
            {"prompt_tokens": 10, "completion_tokens": 2},
        )

    monkeypatch.setattr(candidate_posthoc, "score_items", fake_score_items)

    out_dir = tmp_path / "posthoc"
    assert candidate_posthoc.main(
        [
            "--rc-run-dir",
            str(rc_dir),
            "--fold",
            "0",
            "--candidates",
            "retrieval_k9",
            "--fake-scoring",
            "--output-dir",
            str(out_dir),
        ]
    ) == 0

    rows = list(csv.DictReader((out_dir / "oag_rc_candidate_posthoc_test.csv").open(newline="", encoding="utf-8")))
    assert rows[0]["candidate_id"] == "retrieval_k9"
    assert float(rows[0]["test_qwk"]) == 1.0
    assert rows[0]["split"] == "train-a|val-a|test-a"
    assert rows[0]["train_ids_hash"] == "train-a"
    assert rows[0]["val_ids_hash"] == "val-a"
    assert rows[0]["test_ids_hash"] == "test-a"
    assert (out_dir / "oag_rc_candidate_posthoc_test.md").exists()


def test_aprc_replay_ignores_extra_posthoc_with_mismatched_split_hash(tmp_path):
    root = tmp_path / "runs"
    exp_dir = root / "p1_seed42" / "oag_risk_controlled_k_anchor_k9"
    exp_dir.mkdir(parents=True)
    (exp_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "oag_rc_selected_candidate_id": "retrieval_k9",
                "test_qwk": 0.40,
                "mae": 1.5,
                "high_recall": 0.2,
                "SCI": 0.8,
                "range_coverage": 0.5,
                "score_TV": 0.4,
            }
        ),
        encoding="utf-8",
    )
    (exp_dir / "oag_rc_selected_protocol.json").write_text(
        json.dumps(
            {
                "candidate_id": "retrieval_k9",
                "split_hashes": {
                    "train_ids_hash": "train-a",
                    "val_ids_hash": "val-a",
                    "test_ids_hash": "test-a",
                },
            }
        ),
        encoding="utf-8",
    )
    _write_csv(
        exp_dir / "oag_rc_selection.csv",
        [
            {
                "candidate_id": "retrieval_k9",
                "candidate_family": "retrieval_backbone",
                "val_sel_qwk": "0.40",
                "val_diag_qwk": "0.39",
                "oag_rc_risk_certificate_pass": "True",
                "oag_rc_risk_reject_reasons": "[]",
            },
            {
                "candidate_id": "oag_weighted_local_anchor_only_k9",
                "candidate_family": "ordinal_boundary_budget",
                "val_sel_qwk": "0.55",
                "val_diag_qwk": "0.50",
                "oag_rc_risk_certificate_pass": "True",
                "oag_rc_risk_reject_reasons": "[]",
            },
        ],
    )
    mismatched = tmp_path / "wrong_posthoc.csv"
    _write_csv(
        mismatched,
        [
            {
                "split": "train-b|val-b|test-b",
                "candidate_id": "oag_weighted_local_anchor_only_k9",
                "test_qwk": "0.99",
                "test_mae": "0.1",
                "test_high_recall": "1.0",
                "test_SCI": "1.0",
                "test_range_coverage": "1.0",
                "test_score_TV": "0.0",
            }
        ],
    )

    rows = aprc_replay.build_naive_replay([exp_dir], [mismatched])
    oag_row = next(row for row in rows if row["candidate"] == "oag_weighted_local_anchor_only_k9")

    assert oag_row["test_qwk"] == ""
    assert oag_row["missing_posthoc_test"] is True


def test_aprc_readiness_writes_required_outputs_and_marks_missing_evidence(tmp_path):
    root = tmp_path / "runs"
    exp_dir = root / "p1_seed42" / "oag_risk_controlled_k_anchor_k9"
    exp_dir.mkdir(parents=True)
    (exp_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "oag_rc_selected_candidate_id": "retrieval_k9",
                "test_qwk": 0.40,
                "mae": 1.5,
                "high_recall": 0.2,
                "max_recall": 0.0,
                "SCI": 0.8,
                "range_coverage": 0.5,
                "score_TV": 0.4,
            }
        ),
        encoding="utf-8",
    )
    (exp_dir / "oag_rc_selected_protocol.json").write_text(
        json.dumps(
            {
                "candidate_id": "retrieval_k9",
                "split_hashes": {
                    "train_ids_hash": "train-a",
                    "val_ids_hash": "val-a",
                    "test_ids_hash": "test-a",
                },
            }
        ),
        encoding="utf-8",
    )
    (exp_dir / "config.yaml").write_text(
        "data:\n  essay_set: 1\n  score_min: 2\n  score_max: 12\n"
        "debug:\n  seed: 42\n"
        "anchor_budget:\n  oag_risk_controlled:\n    dynamic_parent_enabled: true\n",
        encoding="utf-8",
    )
    _write_csv(
        exp_dir / "oag_rc_selection.csv",
        [
            {
                "candidate_id": "retrieval_k9",
                "candidate_family": "retrieval_backbone",
                "val_sel_qwk": "0.40",
                "val_diag_qwk": "0.39",
                "oag_rc_objective": "0.40",
                "oag_rc_risk_certificate_pass": "True",
                "oag_rc_risk_reject_reasons": "[]",
            },
            {
                "candidate_id": "oag_weighted_local_anchor_only_k9",
                "candidate_family": "ordinal_boundary_budget",
                "val_sel_qwk": "0.35",
                "val_diag_qwk": "0.34",
                "oag_rc_objective": "0.35",
                "oag_rc_risk_certificate_pass": "True",
                "oag_rc_risk_reject_reasons": "[]",
            },
        ],
    )
    out_dir = tmp_path / "readiness"

    assert readiness.main(["--run-dir", str(root), "--output-dir", str(out_dir)]) == 0

    for name in [
        "aprc_readiness_summary.csv",
        "aprc_readiness_summary.md",
        "aprc_oag_contribution_check.csv",
        "aprc_oag_contribution_check.md",
        "aprc_scale_guard_evidence.csv",
        "aprc_scale_guard_evidence.md",
        "aprc_stability_status.csv",
        "aprc_stability_status.md",
        "aprc_oag_readiness_report.md",
    ]:
        assert (out_dir / name).exists()
    manifest = json.loads((out_dir / "aprc_oag_readiness_manifest.json").read_text(encoding="utf-8"))
    assert manifest["decision"] == "NEED_MISSING_CANDIDATE_RUNS"
