import csv

from scripts.analysis import summarize_oag_parent_ablation as summary


def _write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_oag_parent_ablation_summary_marks_oag_close_to_baseline(tmp_path):
    table = tmp_path / "p1" / "phase1_comparison_table.csv"
    _write_table(
        table,
        [
            {"method": "static_k_anchor", "k": "9", "test_qwk": "0.50", "high_recall": "0.1"},
            {"method": "retrieval_k_anchor", "k": "9", "test_qwk": "0.51", "high_recall": "0.1"},
            {"method": "ordinal_anchor_graph_k_anchor", "k": "9", "test_qwk": "0.49", "high_recall": "0.2"},
        ],
    )

    rows, prompt_summary = summary.summarize_prompt(table)
    assert len(rows) == 3
    assert prompt_summary["prompt"] == "P1"
    assert prompt_summary["best_oag_method"] == "ordinal_anchor_graph_k_anchor"
    assert abs(prompt_summary["best_oag_minus_best_baseline_qwk"] - (-0.02)) < 1e-9


def test_oag_parent_ablation_cli_writes_outputs(tmp_path):
    root = tmp_path / "runs"
    table = root / "p2" / "phase1_comparison_table.csv"
    _write_table(
        table,
        [
            {"method": "retrieval_k_anchor", "k": "9", "test_qwk": "0.40"},
            {"method": "ordinal_anchor_graph_retrieval_grounded_k_anchor", "k": "9", "test_qwk": "0.42"},
        ],
    )
    out = tmp_path / "analysis"

    assert summary.main(["--run-root", str(root), "--output-dir", str(out)]) == 0

    assert (out / "oag_parent_ablation_comparison.csv").exists()
    assert (out / "oag_parent_ablation_prompt_summary.csv").exists()
    assert (out / "oag_parent_ablation_summary.md").exists()
