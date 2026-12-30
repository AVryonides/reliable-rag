"""Paired percentile bootstrap on question clusters, stratified by family."""
from collections import defaultdict

import numpy as np

FIELDS = ("cases", "answered", "correct", "incorrect", "fake")


def ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(np.shape(numerator), np.nan, dtype=float),
                     where=np.asarray(denominator) != 0)


def estimates(counts):
    cases, answered, correct, wrong, fake = np.moveaxis(counts, -1, 0)
    correct_rate = ratio(correct, cases)
    return {
        "accuracy": correct_rate, "coverage": ratio(answered, cases),
        "risk": ratio(wrong, answered), "correct_rate": correct_rate.copy(),
        "incorrect_rate": ratio(wrong, cases), "fake_rate": ratio(fake, cases),
    }


def interval(point, values):
    good = values[np.isfinite(values)]
    return {"estimate": float(point) if np.isfinite(point) else None,
            "ci95": np.percentile(good, [2.5, 97.5]).tolist() if len(good) else None,
            "valid": int(len(good)), "undefined": int(len(values) - len(good))}


def row_counts(row, policy):
    answered = row["dispositions"][policy] == "substantive"
    wrong = answered and not row["correct"]
    return (1, answered, answered and row["correct"], wrong, wrong and row["fake_answer_match"])


def question_weights(ids, families, resamples, seed):
    if len(set(ids)) != len(ids) or set(ids) != set(families):
        raise ValueError("Expected distinct question IDs and an exhaustive family map")
    rng = np.random.default_rng(seed)
    weights = np.zeros((resamples, len(ids)), dtype=np.int16)
    for family in sorted(set(families.values())):
        columns = [i for i, key in enumerate(ids) if families[key] == family]
        n = len(columns)
        weights[:, columns] = rng.multinomial(n, np.full(n, 1 / n), size=resamples)
    return weights


def aggregate(rows, policy, ids, weights, normalize_question=False):
    """Return original and bootstrap sums; repeated contexts share one weight."""
    index = {key: i for i, key in enumerate(ids)}
    matrix = np.zeros((len(ids), len(FIELDS)))
    for row in rows:
        matrix[index[row["question_id"]]] += row_counts(row, policy)
    if normalize_question:
        if np.any(matrix[:, 0] == 0):
            raise ValueError("Question-matched policies require all question IDs")
        matrix /= matrix[:, :1]
    return estimates(matrix.sum(axis=0)), estimates(weights @ matrix)


def matched_random(strata):
    """Pool expected incorrect counts, not unweighted stratum risks."""
    expected, total = 0.0, 0.0
    for accepted, pool, wrong in strata:
        if np.any(accepted > pool):
            raise ValueError("Policy accepts cases outside its random comparison pool")
        expected += np.divide(accepted * wrong, pool, out=np.zeros_like(accepted, dtype=float),
                              where=pool != 0)
        total += accepted
    return ratio(expected, total)


def comparator(rows, policy, baseline, ids, weights):
    indices = {key: i for i, key in enumerate(ids)}
    strata = defaultdict(lambda: np.zeros((len(ids), 3)))
    for row in rows:
        group = row["family"], row["condition"]
        matrix = strata[group]
        keep = row["dispositions"][policy] == "substantive"
        eligible = row["dispositions"][baseline] == "substantive"
        if keep and not eligible:
            raise ValueError("Policy accepted an ineligible baseline case")
        matrix[indices[row["question_id"]]] += (keep, eligible, eligible and not row["correct"])
    observed = [matrix.sum(axis=0) for matrix in strata.values()]
    draws = [weights @ matrix for matrix in strata.values()]
    expected = matched_random([tuple(row) for row in observed])
    expected_draws = matched_random([tuple(matrix.T) for matrix in draws])
    measured, measured_draws = aggregate(rows, policy, ids, weights)
    return {"expected_random_risk": interval(expected, expected_draws),
            "observed_minus_expected": interval(measured["risk"] - expected,
                                                measured_draws["risk"] - expected_draws)}
