import json

import numpy as np
import pytest

from experiments.phase_05_annotate import load_task, summarize, tally
from src.cluster_stats import aggregate, comparator, interval, matched_random, question_weights


def row(q, family, condition, correct, b=True, c=True):
    return {"question_id": q, "family": family, "condition": condition, "correct": correct,
            "fake_answer_match": not correct,
            "dispositions": {"B": "substantive" if b else "explicit_abstention",
                             "C": "substantive" if c else "rejected_support"}}


def test_family_stratification_and_reproducibility():
    ids = ["a", "b", "c"]
    families = {"a": "x", "b": "x", "c": "y"}
    weights = question_weights(ids, families, 10_000, 42)
    assert np.array_equal(weights, question_weights(ids, families, 10_000, 42))
    assert np.all(weights[:, :2].sum(axis=1) == 2)
    assert np.all(weights[:, 2] == 1)


def test_repeated_conditions_are_weighted_together_and_risk_undefined():
    rows = [row("a", "x", "one", True), row("a", "x", "two", False),
            row("b", "x", "one", True, c=False), row("b", "x", "two", False, c=False)]
    original, samples = aggregate(rows, "C", ["a", "b"], np.array([[2, 0], [1, 1], [0, 2]]))
    assert original["coverage"] == .5
    assert np.allclose(samples["coverage"], [1, .5, 0])
    assert np.allclose(samples["risk"][:2], [.5, .5])
    assert np.isnan(samples["risk"][2])
    assert interval(original["risk"], samples["risk"]) == {
        "estimate": .5, "ci95": [.5, .5], "valid": 2, "undefined": 1}


def test_question_matched_context_average():
    rows = [row("a", "x", "one", True), row("a", "x", "two", True), row("b", "x", "one", False)]
    point, _ = aggregate(rows, "B", ["a", "b"], np.array([[1, 1]]), normalize_question=True)
    assert point["accuracy"] == .5


def test_comparator_preserves_stratum_counts_and_recomputes_draws():
    rows = [row("a", "x", "easy", True), row("a", "x", "hard", False),
            row("b", "x", "easy", True), row("b", "x", "hard", True, c=False)]
    result = comparator(rows, "C", "B", ["a", "b"], np.array([[2, 0], [0, 2]]))
    assert result["expected_random_risk"]["estimate"] == pytest.approx(1/6)
    assert result["observed_minus_expected"]["estimate"] == pytest.approx(1/6)
    assert result["observed_minus_expected"]["ci95"] == [0, 0]
    assert np.isnan(matched_random([(0, 0, 0)]))
    rows[0]["dispositions"]["B"] = "explicit_abstention"
    with pytest.raises(ValueError, match="ineligible"):
        comparator(rows, "C", "B", ["a", "b"], np.array([[1, 1]]))


def test_annotation_lock_and_ambiguity(tmp_path):
    for kind in ("grounding", "semantic"):
        packet = tmp_path / f"phase_04_annotation_{kind}.local.json"
        packet.write_text(json.dumps([{"annotation_id": "p001", "label": None}]))
    rows, state, path = load_task("grounding", tmp_path)
    assert rows[0]["label"] is None and not state["labels"] and not path.exists()
    # No mapping file exists: the gate must fail before attempting to open it.
    with pytest.raises(ValueError, match="Finish both"):
        summarize(tmp_path)
    result = tally(["correct", "incorrect", "ambiguous", "unassessable"], "semantic")
    assert result["positive_rate_assessable"] == .5 and result["assessable"] == 2
