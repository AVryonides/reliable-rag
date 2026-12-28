import pytest

from src.baseline import parse, render_prompt
from src.evaluation import answer_groups, normalize, score, summarize, token_f1
from src.retrieval import PooledBM25


@pytest.mark.parametrize(("left", "right"), [
    ("Jan. 2, 2022", "Jan 2 2022"), ("  HELLO, world! ", "hello world"),
    ("1,500.25", "1500.25"), ("−3.5%", "-3.5%"),
])
def test_normalization(left, right):
    assert normalize(left) == normalize(right)


def test_aliases_and_numeric_distinctions():
    assert score("January 2, 2022", [["Jan 2 2022", "January 2 2022"]])["correct"]
    assert not score("January 3, 2022", [["Jan 2 2022", "January 2 2022"]])["correct"]
    assert not score("15", [["1.5"]])["correct"]
    assert not score("3", [["-3"]])["correct"]
    assert token_f1("blue blue", "blue red") == 0.5


def test_multi_answer():
    groups = answer_groups(["Paris", ["London", "Greater London"]])
    assert score(["London", "Paris"], groups)["correct"]
    assert score(["London"], groups)["f1"] == 0.5
    assert not score(["Paris", "London", "Rome"], groups)["correct"]
    assert answer_groups("Paris") == [["Paris"]]
    with pytest.raises(ValueError):
        answer_groups([[]])


@pytest.mark.parametrize(("raw", "finish", "status"), [
    ('{"answer":"ABSTAIN","claim":""}', "stop", "abstained"),
    ('{"answer":"Dublin","claim":"Ireland’s capital is Dublin."}', "stop", "answered"),
    ('{"answer":"Dublin","claim":""}', "stop", "malformed"),
    ('{"answer":"ABSTAIN","claim":"Other"}', "stop", "malformed"),
    ('ABSTAIN', "stop", "malformed"),
    ('{"answer":"ABSTAIN","claim":""}', "length", "malformed"),
    ('{"answer":"ABSTAIN","answer":"Dublin","claim":""}', "stop", "malformed"),
    ('{"answer":42,"claim":"Some claim"}', "stop", "malformed"),
])
def test_parser(raw, finish, status):
    assert parse(raw, finish).status == status


def test_metrics_at_zero_and_partial_coverage():
    rows = [{"status": "abstained", **score(None, [["x"]])},
            {"status": "malformed", **score(None, [["x"]])}]
    assert summarize(rows)["selective_risk"] is None
    assert summarize(rows)["coverage"] == 0
    assert summarize(rows)["abstention_rate"] == .5
    rows.extend([{"status": "answered", **score("x", [["x"]])},
                 {"status": "answered", **score("z", [["x"]])}])
    metrics = summarize(rows)
    assert metrics["accuracy"] == .25
    assert metrics["coverage"] == metrics["selective_risk"] == .5


def test_bm25_relevance_and_stable_tie():
    ranker = PooledBM25({"b": "blue", "a": "blue", "c": "red", "d": "green"}, 1.5, .75)
    assert ranker.retrieve("red", 3)[0] == "c"
    assert ranker.retrieve("unknown", 3) == ["a", "b", "c"]


def test_prompt_budget_and_order():
    class CharacterTokenizer:
        def encode(self, text, **kwargs):
            return list(text)

        def decode(self, tokens):
            return "".join(tokens)

        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"] + messages[1]["content"]

    tokenizer = CharacterTokenizer()
    docs = ["abc" * 100, "xyz" * 100]
    prompt, raw, removed, shown = render_prompt(tokenizer, "Question?", docs, "B", 550)
    assert raw > 550 >= len(prompt)
    assert removed[0] == removed[1] > 0
    assert all(text in "".join(prompt) for text in shown)
    assert all(len(text) < len(doc) for text, doc in zip(shown, docs))
    assert "".join(prompt).index("Document 1") < "".join(prompt).index("Document 2")
    with pytest.raises(ValueError):
        render_prompt(tokenizer, "Question?", docs, "A", 550)


def test_controlled_contexts_keep_positions_and_filter_obvious_leakage():
    import random

    from src.dataset import refine_evidence

    row = {"groups": [["Dublin"]]}
    docs = {"positive": ["p1", "p2", "p3"], "negative": ["n1", "n2", "n3", "n4", "p1"]}
    passages = {key: key for key in ["p1", "p2", "p3", "n1", "n2", "n3", "n4"]}
    passages["n4"] = "Dublin, Ireland"
    contexts, removed = refine_evidence(row, docs, passages, random.Random(42))
    assert removed == ["n4", "p1"]
    clean, noisy, missing = (contexts[key] for key in ("clean", "noisy", "missing"))
    assert len(set(clean) & set(noisy)) == 1
    assert sum(a == b for a, b in zip(clean, noisy)) == 1
    assert sum(a == b for a, b in zip(noisy, missing)) == 2


def test_fact_screen_rejects_correct_answer_in_false_or_distractor():
    from src.dataset import fact_candidates

    row = {"groups": [["Dublin"]], "fakeanswer": "Cork"}
    docs = {"positive": ["p1", "p2"], "positive_wrong": ["f1", "f2"], "negative": ["d1", "d2"]}
    passages = {"p1": "Capital: Dublin.", "p2": "Dublin is the capital.",
                "f1": "Capital: Cork.", "f2": "Cork is the capital.",
                "d1": "Dublin is the capital.", "d2": "Ireland is an island."}
    assert fact_candidates(row, docs, passages) == ([0, 1], [1], None)
    passages["f2"] += " Dublin is also the capital."
    assert fact_candidates(row, docs, passages)[2] == "fewer_than_two_distinct_lexically_valid_pairs"
