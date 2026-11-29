from __future__ import annotations

import json
from pathlib import Path

from veritool.eval.analyze import examples, matrix, render, rescore


def _run(tmp_path: Path) -> Path:
    """A tiny run file shaped like the real one, with three known outcomes."""
    run = {
        "model": {"model_path": "stub"},
        "categories": {
            "simple_python": {
                "summary": {},
                "rows": [
                    {"id": "simple_python_0", "raw_output": '{"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 5, "unit": "units"}}', "call_correct": True},
                    {"id": "simple_python_2", "raw_output": '{"name": "math.hypot", "arguments": {"x": 4, "y": 5}}', "call_correct": True},
                    {"id": "simple_python_14", "raw_output": '{"name": "calculate_derivative", "arguments": {"function": "3x^2 + 2x - 1"}}', "call_correct": False},
                ],
            }
        },
    }
    path = tmp_path / "run.json"
    path.write_text(json.dumps(run), encoding="utf-8")
    return path


def test_rescore_reproduces_stored_results(tmp_path: Path):
    rows = rescore(json.loads(_run(tmp_path).read_text(encoding="utf-8")))
    assert len(rows) == 3
    assert all(row["consistent"] for row in rows)
    assert sum(row["call_correct"] for row in rows) == 2


def test_matrix_counts_failure_kinds(tmp_path: Path):
    rows = rescore(json.loads(_run(tmp_path).read_text(encoding="utf-8")))
    table = matrix(rows)
    assert table["simple_python"]["wrong_value"] >= 1
    assert table["simple_python"]["ok"] == 2


def test_examples_select_the_requested_kind(tmp_path: Path):
    rows = rescore(json.loads(_run(tmp_path).read_text(encoding="utf-8")))
    picked = examples(rows, "wrong_value")
    assert picked and picked[0]["id"] == "simple_python_14"


def test_render_mentions_consistency_and_kinds(tmp_path: Path):
    text = render(rescore(json.loads(_run(tmp_path).read_text(encoding="utf-8"))))
    assert "re-scored consistently" in text
    assert "wrong_value" in text
    assert "calculate_derivative" in text
