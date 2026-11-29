from __future__ import annotations

import pytest

from veritool.eval.compare import comparison, overall, render


def _run(scores: dict[str, float], avg_calls: float = 1.0) -> dict:
    categories = {
        category: {"rows": [], "summary": {"call_correct": value, "avg_calls": avg_calls}}
        for category, value in scores.items()
    }
    total = sum(scores.values()) / len(scores)
    return {
        "categories": categories,
        "overall": {"n": 200, "parse_rate": 1.0, "call_correct": total, "avg_calls": avg_calls},
    }


def test_deltas_are_against_the_first_run():
    base = _run({"simple_python": 1.0, "multiple": 0.90, "parallel": 0.88, "irrelevance": 0.94})
    tuned = _run({"simple_python": 1.0, "multiple": 0.95, "parallel": 0.92, "irrelevance": 0.90})
    rows = comparison({"base": base, "tuned": tuned})
    by_category = {row["category"]: row for row in rows}
    assert by_category["multiple"]["tuned_delta"] == pytest.approx(0.05)
    assert by_category["parallel"]["tuned_delta"] == pytest.approx(0.04)
    assert by_category["irrelevance"]["tuned_delta"] == pytest.approx(-0.04)


def test_overall_reports_the_same_direction():
    base = _run({"simple_python": 1.0, "multiple": 0.90, "parallel": 0.88, "irrelevance": 0.94})
    tuned = _run({"simple_python": 1.0, "multiple": 0.95, "parallel": 0.92, "irrelevance": 0.90})
    rows = {row["model"]: row for row in overall({"base": base, "tuned": tuned})}
    assert rows["base"]["delta_vs_reference"] == pytest.approx(0.0)
    assert rows["tuned"]["delta_vs_reference"] > 0


def test_render_calls_out_the_abstention_tradeoff():
    base = _run({"simple_python": 1.0, "multiple": 0.90, "parallel": 0.88, "irrelevance": 0.94})
    tuned = _run({"simple_python": 1.0, "multiple": 0.95, "parallel": 0.92, "irrelevance": 0.80})
    text = render({"base": base, "tuned": tuned})
    assert "irrelevance" in text
    assert "not to call better" in text
    assert "+0.050" in text
