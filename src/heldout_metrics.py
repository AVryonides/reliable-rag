"""Descriptive held-out metrics; no threshold fitting or interval estimation."""
import math
import random
import statistics
from collections import Counter

from src.verification import decision

STATUSES = ("explicit_abstention", "implicit_abstention", "malformed", "verification_invalid",
            "rejected_support", "rejected_contradiction")


def dispositions(candidate, verified, policies):
    state = candidate["semantic_status"]
    results = {"B": state}
    for name, cutoff in policies.items():
        support = cutoff["support"]
        if support is None:
            results[name] = ("verification_invalid" if state == "substantive"
                             and verified["verification_status"] != "scored" else state)
        else:
            results[name] = decision(candidate, verified, support, cutoff["contradiction"])
    return results


def describe(values):
    ordered = sorted(values)
    if not ordered:
        return None
    return {"n": len(ordered), "mean": statistics.mean(ordered), "median": statistics.median(ordered),
            "p95": ordered[math.ceil(0.95 * len(ordered)) - 1]}


def summarize(rows, policy, seed, group):
    if not rows:
        raise ValueError("No cases for metric group")
    n = len(rows)
    counts = Counter(row["dispositions"][policy] for row in rows)
    answered = counts["substantive"]
    accepted = [row for row in rows if row["dispositions"][policy] == "substantive"]
    baseline = [row for row in rows if row["semantic_status"] == "substantive"]
    correct = sum(row["correct"] for row in accepted)
    wrong = answered - correct
    gated = policy not in ("A", "B")
    rejected_correct = None if policy == "A" else 0
    if gated:
        rejected_correct = sum(row["correct"] for row in baseline) - correct
    response_types = Counter()
    if rows[0]["family"] == "fact":
        for row in rows:
            state = row["dispositions"][policy]
            if state == "substantive":
                state = ("reference_correct" if row["correct"] else
                         "fake_answer" if row["fake_answer_match"] else "other_incorrect")
            response_types[state] += 1
        for label in ("reference_correct", "fake_answer", "other_incorrect", *STATUSES):
            response_types.setdefault(label, 0)
    random_comparator = None
    if gated and answered:
        ordered = sorted(baseline, key=lambda row: row["case_id"])
        draw = random.Random(f"{seed}:phase04:{group}:{policy}").sample(ordered, answered)
        random_comparator = {
            "accepted": answered,
            "expected_risk": sum(not row["correct"] for row in baseline) / len(baseline),
            "seeded_draw_risk": sum(not row["correct"] for row in draw) / len(draw),
        }
    return {
        "n": n, "strict_exact_match": correct / n, "accuracy": correct / n,
        "token_f1": sum(row["f1"] for row in accepted) / n,
        "coverage": answered / n, "answered": answered,
        "risk": wrong / answered if answered else None,
        "counts": {name: counts[name] for name in ("substantive", *STATUSES)},
        "rates": {name: counts[name] / n for name in STATUSES},
        "correct_returned": correct, "incorrect_returned": wrong,
        "correct_rejected_vs_B": rejected_correct,
        "retention_vs_B": answered / len(baseline) if baseline and policy != "A" else None,
        "latency_seconds": describe(row["latency_seconds"][policy] for row in rows),
        "verification_overhead_seconds": describe(
            row["overhead_seconds"][policy] for row in rows
        ) if gated else None,
        "random_rejection": random_comparator, "counterfactual_counts": dict(response_types),
    }
