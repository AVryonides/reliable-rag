import json

import pytest

from src.annotation import annotation_summary, packets
from src.baseline import Parsed, parse
from src.dataset import MANIFEST
from src.evaluation import claim_consistency, score, semantic_status, strict_tokens
from src.protocol import PHASE3_MANIFEST, development_ids, fact_contexts
from src.thresholds import grid_search
from src.verification import CachedPairs, aggregate, decision, validate_labels, verify_candidate


@pytest.mark.parametrize(("parsed", "expected"), [
    (parse('{"answer":"ABSTAIN","claim":""}', "stop"), "explicit_abstention"),
    (Parsed("malformed"), "malformed"),
    (Parsed("answered", "Insufficient information.", "The evidence does not establish a date."),
     "implicit_abstention"),
    (Parsed("answered", "I don't know.", "The time is not specified in the documents."),
     "implicit_abstention"),
    (Parsed("answered", "Probably 48 megapixels.", "The camera likely has 48 megapixels."),
     "substantive"),
    (Parsed("answered", "The documents do not provide certainty, but Paris is the best answer.",
            "Paris is the capital."), "substantive"),
    (Parsed("answered", "Insufficient information.", "Paris is the capital."), "substantive"),
])
def test_semantic_classification(parsed, expected):
    assert semantic_status(parsed) == expected
    assert parsed.status != "implicit_abstention"


@pytest.mark.parametrize(("left", "right"), [
    ("$68.7 billion", "€68.7 billion"), ("48 mm", "48 megapixels"),
    ("2021-08-03", "2021-03-08"), ("-48", "48"), ("0.10%", "0.10"),
    ("5‰", "5"), ("2–3", "2 3"), ("12:30", "12 30"), ("<=5", "<5"), ("≈5", "5"),
    ("− 5", "5"), ("1 mW", "1 MW"), ("12 GB", "12 Gb"), ("10²", "102"), ("½", "1 2"),
])
def test_strict_qty_distinctions(left, right):
    assert not score(left, [[right]], strict_tokens)["correct"]


def test_strict_metrics_stay_separate_from_semantic_assessment():
    assert not score("68.7 billion dollars", [["$68.7 billion"]], strict_tokens)["correct"]
    assert not score("48-megapixel", [["48"]], strict_tokens)["correct"]
    assert score("$1,500.25", [["$1500.25"]], strict_tokens)["correct"]
    assert score("Jan. 2, 2022", [["Jan 2 2022"]], strict_tokens)["correct"]
    rows = [{"annotation_id": str(i), "label": label}
            for i, label in enumerate(["correct", "incorrect", "ambiguous", "unassessable", None])]
    assert annotation_summary(rows, "semantic")["semantic_accuracy_assessable"] == .5
    assert annotation_summary(rows, "semantic")["semantic_accuracy_denominator"] == 2


def test_label_mapping_and_aggregation():
    assert validate_labels({"0": "contradiction", "1": "entailment", "2": "neutral"})[1] == "entailment"
    with pytest.raises(ValueError):
        validate_labels({0: "entailment", 1: "contradiction", 2: "neutral"})
    assert aggregate([{"entailment": .8, "contradiction": .1},
                      {"entailment": .2, "contradiction": .7}]) == (.8, .7)


@pytest.mark.parametrize("status", ["explicit_abstention", "implicit_abstention", "malformed"])
def test_non_substantive_is_preserved(status):
    row = {"semantic_status": status}
    scores = verify_candidate(row, None)
    assert decision(row, scores, .5) == status
    assert decision(row, scores, .5, .5) == status


def test_threshold_boundaries():
    row = {"semantic_status": "substantive"}
    scores = {"verification_status": "scored", "support": .5, "contradiction": .3}
    assert decision(row, scores, .5) == "substantive"
    assert decision(row, scores, .5, .3) == "rejected_contradiction"
    assert decision(row, scores, .5, .31) == "substantive"
    assert decision(row, scores, .51) == "rejected_support"


def test_reuse_and_visible_evidence_only():
    calls = []

    def fake(batch):
        calls.extend(batch)
        return [{"entailment": .9, "contradiction": .05, "neutral": .05} for _ in batch]

    cached = CachedPairs(fake, 4)
    row = {"semantic_status": "substantive", "answer": "Dublin", "claim": "Dublin is the capital.",
           "shown_documents": ["Visible prefix.", "Second visible prefix."]}
    original = row.copy()
    scores = verify_candidate(row, cached)
    replayed = verify_candidate(row, cached)
    assert scores["nli_new_pairs"] == 2 and replayed["nli_new_pairs"] == 0
    assert replayed["passages"] == scores["passages"]
    assert len(calls) == 2
    assert [premise for premise, _ in calls] == row["shown_documents"]
    assert decision(row, scores, .8) == decision(row, scores, .8, .3) == "substantive"
    assert row == original


def test_inconsistent_claim_blocks_nli():
    assert claim_consistency("48", "The answer is 480.") == "answer_not_surface_aligned"
    assert claim_consistency("Paris", "London rather than Paris is the capital.")
    assert claim_consistency("48", "The camera has 48 megapixels.") is None
    row = {"semantic_status": "substantive", "answer": "Dublin", "claim": "Cork is the capital.",
           "shown_documents": ["Dublin is the capital."]}
    assert decision(row, verify_candidate(row, None), 0) == "verification_invalid"


def test_grid_target_fallback_and_undefined_zero_coverage():
    config = {"support": [0.0, .8, .95], "contradiction": [.3, .7], "max_selective_risk": .2,
              "minimum_retention": .5}
    rows = [{"semantic_status": "substantive", "correct": correct} for correct in (True, False)]
    scores = [{"verification_status": "scored", "support": level, "contradiction": .1}
              for level in (.9, .7)]
    grid, selected = grid_search(rows, scores, config)
    assert selected["C"]["target_met"]
    assert selected["C"]["point"]["support"] == .8
    assert selected["D"]["point"]["contradiction"] == .7
    assert all(point["risk"] is None for point in grid if point["support"] == .95)
    config["minimum_retention"] = 1.0
    _, selected = grid_search(rows, scores, config)
    assert not selected["C"]["target_met"] and selected["C"]["point"]["risk"] == .5
    _, selected = grid_search([{"semantic_status": "explicit_abstention"}], [{}], config)
    assert selected["D"]["point"] is None


def test_frozen_manifest_dev_isolation_and_slot_matching():
    base = json.loads(MANIFEST.read_text())
    manifest = json.loads(PHASE3_MANIFEST.read_text())
    assert len(development_ids(manifest, base)) == 40
    positions = set()
    for key in manifest["splits"]["fact_test"] + manifest["splits"]["fact_dev"]:
        item = manifest["evidence"][key]
        correct, conflicting, false = (item["contexts"][label] for label in
                                        ("correct", "conflicting", "false_only"))
        positions.add(item["slot_order"].index(1))
        assert sum(a == b for a, b in zip(correct, conflicting)) == 2
        assert sum(a == b for a, b in zip(correct, false)) == 1
        assert sum(a == b for a, b in zip(conflicting, false)) == 2
    assert positions == {0, 1, 2}
    manifest["splits"]["fact_dev"].append(base["splits"]["fact_test"][0])
    with pytest.raises(ValueError, match="Overlapping"):
        development_ids(manifest, base)


def test_slot_arrangement_and_blinded_packets():
    docs = {"positive": ["a", "b"], "positive_wrong": ["x", "y"], "negative": ["d"]}
    contexts = fact_contexts(docs, [0, 1, 0], [1, 2, 0])
    assert contexts == {"correct": ["b", "d", "a"], "conflicting": ["y", "d", "a"],
                        "false_only": ["y", "d", "x"]}
    data = {"rgb:fact:001": {"query": "Where?", "groups": [["Paris"]]}}
    candidate = {"question_id": "rgb:fact:001", "system": "B", "condition": "conflicting",
                 "semantic_status": "substantive", "answer": "Paris", "claim": "It was Paris.",
                 "shown_documents": ["Visible prefix."], "support": .9}
    result = packets([candidate], data, {"per_dataset_condition": 3}, 42)
    assert result == packets([candidate], data, {"per_dataset_condition": 3}, 42)
    grounding = result["grounding"][0]
    assert grounding["evidence"] == ["Visible prefix."]
    assert not {"system", "condition", "support", "reference_answer_groups"} & grounding.keys()
    assert "evidence" not in result["semantic"][0]
