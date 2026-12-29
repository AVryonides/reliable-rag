from types import SimpleNamespace

import pytest
import yaml

from experiments.phase_04_run import generate
from experiments.phase_04_verify import prediction_digest, score_cases, validate_verified
from src.heldout import (POLICIES, atomic_json, case_path, heldout_cases, load_cases, read_protocol,
                         validate_prediction)
from src.heldout_metrics import dispositions, summarize
from src.verification import CachedPairs


def test_frozen_plan_and_case_counts():
    frozen, manifest, expected = read_protocol()
    assert frozen["policies"]["C"] == {"support": .3, "contradiction": None}
    assert frozen["policies"]["D"] == {"support": .3, "contradiction": 1.0}
    assert frozen["policies"]["D_active"] == {"support": .3, "contradiction": .8}
    assert frozen["policies"]["guard_only"] == {"support": None, "contradiction": None}
    assert len(expected) == 700
    assert sum(condition == "none" for _, condition, _ in expected.values()) == 150
    assert not {key for key, _, _ in expected.values()}.intersection(
        manifest["splits"]["refine_dev"] + manifest["splits"]["fact_dev"]
    )
    manifest["evidence"][manifest["splits"]["refine_test"][0]]["contexts"].pop("natural")
    with pytest.raises(ValueError, match="Unexpected family or conditions"):
        heldout_cases(manifest, {"splits": manifest["splits"]}, frozen["counts"])


def test_tampered_threshold_is_rejected(monkeypatch, tmp_path):
    import src.heldout as heldout

    settings = yaml.safe_load(heldout.PHASE4_CONFIG.read_text())
    settings["policies"]["D_active"]["contradiction"] = .9
    path = tmp_path / "altered.yaml"
    path.write_text(yaml.safe_dump(settings))
    monkeypatch.setattr(heldout, "PHASE4_CONFIG", path)
    with pytest.raises(ValueError, match="Frozen policies changed"):
        read_protocol()


def test_atomic_checkpoint_and_completeness(tmp_path):
    expected = {"a": None, "b": None}
    atomic_json(case_path(tmp_path, "a"), {"item": 1})
    (tmp_path / "b.tmp").write_text("interrupted write")
    assert load_cases(tmp_path, expected) == {"a": {"item": 1}}
    with pytest.raises(ValueError, match="missing"):
        load_cases(tmp_path, expected, require_complete=True)
    atomic_json(case_path(tmp_path, "b"), {"item": 2})
    assert len(load_cases(tmp_path, expected, require_complete=True)) == 2
    atomic_json(case_path(tmp_path, "c"), {})
    with pytest.raises(ValueError, match="Unexpected"):
        load_cases(tmp_path, expected)


def test_generation_resume_and_shared_candidates(tmp_path):
    calls = []
    docs = {"a": "Capital of Ireland: Dublin.", "b": "Ireland is an island.", "c": "Dublin is a city."}
    case = "rgb:refine:987"
    expected = {f"{case}|none": (case, "none", []),
                f"{case}|clean": (case, "clean", list(docs)),
                f"{case}|noisy": (case, "noisy", list(docs))}
    src = {case: {"groups": [["Dublin"]], "query": "What is Ireland's capital?"}}
    frozen = {"generation": {"retrieval": {"k1": 1.5, "b": .75, "top_k": 3}, "generation": {}}}

    class FakeQwen:
        mx = SimpleNamespace(get_peak_memory=lambda: 0)

        def __init__(self, _settings, fail=False):
            self.fail = fail

        def run(self, system, question, evidence):
            if "capital?" in question:
                if self.fail and system == "B":
                    raise RuntimeError("interruption")
                calls.append((system, question))
            return {"raw_output": '{"answer":"Dublin","claim":"Dublin is the capital."}',
                    "finish_reason": "stop", "inference_seconds": .2, "generation_seconds": .1,
                    "shown_documents": evidence, "removed_document_tokens": [0] * len(evidence),
                    "status": "answered", "answer": "Dublin", "claim": "Dublin is the capital."}

    folder = tmp_path / "predictions"
    with pytest.raises(RuntimeError, match="interruption"):
        generate(frozen, expected, src, docs, {case: {"positive": list(docs)}}, folder,
                 model_factory=lambda s: FakeQwen(s, fail=True))
    assert len(load_cases(folder, expected)) == 1
    generate(frozen, expected, src, docs, {case: {"positive": list(docs)}}, folder, model_factory=FakeQwen)
    saved = load_cases(folder, expected, require_complete=True)
    assert [system for system, _ in calls] == ["A", "B"]
    assert saved[f"{case}|noisy"]["generation_reused"]
    saved[f"{case}|clean"]["shown_documents"].reverse()
    with pytest.raises(ValueError, match="Visible evidence"):
        validate_prediction(saved[f"{case}|clean"], expected[f"{case}|clean"], docs)


def test_ablation_boundaries_and_same_b_answer():
    row = {"semantic_status": "substantive", "answer": "Dublin"}
    verified = {"verification_status": "scored", "support": .30, "contradiction": .80}
    assert dispositions(row, verified, POLICIES) == {
        "B": "substantive", "guard_only": "substantive", "C": "substantive",
        "D": "substantive", "D_active": "rejected_contradiction",
    }
    assert row["answer"] == "Dublin"
    assert dispositions(row, {**verified, "support": .29}, POLICIES)["guard_only"] == "substantive"
    assert dispositions(row, {"verification_status": "invalid"}, POLICIES)["guard_only"] == "verification_invalid"
    for state in ("explicit_abstention", "implicit_abstention", "malformed"):
        assert set(dispositions({"semantic_status": state}, {}, POLICIES).values()) == {state}


def test_nli_resume_repopulates_passage_cache(tmp_path):
    calls = []
    first = {"semantic_status": "substantive", "answer": "Dublin",
             "claim": "Dublin is the capital.", "shown_documents": ["Dublin is Ireland's capital."]}
    second = {**first, "shown_documents": [*first["shown_documents"], "A second supporting snippet."]}

    class FakeNLI:
        labels = {0: "contradiction", 1: "entailment", 2: "neutral"}

        def __init__(self, _settings):
            self.pairs = CachedPairs(self.batch_score, 4)

        def batch_score(self, batch):
            calls.extend(batch)
            return [{"entailment": .9, "contradiction": .05, "neutral": .05} for _ in batch]

    checkpoints = tmp_path / "verification"
    saved = score_cases({}, {"first": first}, checkpoints, model_factory=FakeNLI)
    assert saved["first"]["candidate_sha256"] == prediction_digest(first)
    calls.clear()
    saved = score_cases({}, {"first": first, "second": second}, checkpoints, model_factory=FakeNLI)
    assert saved["second"]["scores"]["nli_new_pairs"] == 1
    assert calls[-1] == (second["shown_documents"][1], second["claim"])
    with pytest.raises(ValueError, match="different candidate"):
        validate_verified(second, saved["first"])


def test_metrics_preserve_null_risk_and_fake_adoption():
    rows = []
    for i, correct in enumerate((True, False)):
        rows.append({"case_id": str(i), "family": "fact", "semantic_status": "substantive",
                     "correct": correct, "f1": int(correct), "fake_answer_match": not correct,
                     "dispositions": {"B": "substantive", "C": "rejected_support"},
                     "latency_seconds": {"B": 1.0, "C": 1.1}, "overhead_seconds": {"C": .1}})
    baseline = summarize(rows, "B", 42, "fact/test")
    filtered = summarize(rows, "C", 42, "fact/test")
    assert baseline["risk"] == .5 and baseline["counterfactual_counts"]["fake_answer"] == 1
    assert filtered["risk"] is None and filtered["coverage"] == 0
    assert filtered["correct_rejected_vs_B"] == 1 and filtered["rates"]["rejected_support"] == 1
    rows[0]["dispositions"]["C"] = "substantive"
    filtered = summarize(rows, "C", 42, "fact/test")
    assert filtered["strict_exact_match"] == .5
    assert filtered["risk"] == 0 and filtered["retention_vs_B"] == .5
    assert filtered["random_rejection"]["expected_risk"] == .5
