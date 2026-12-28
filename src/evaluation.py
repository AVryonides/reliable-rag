"""Answer scoring; evidence support is a separate human judgement."""
import re
import unicodedata
from collections import Counter

from scipy.optimize import linear_sum_assignment

TOKEN = re.compile(r"[+-]?[0-9]+(?:[.,][0-9]+)*%?|[^\W\d_]+", re.UNICODE)


def tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("−", "-")
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    return TOKEN.findall(text)


def normalize(text):
    return " ".join(tokens(text))


def answer_groups(value):
    outer = value if isinstance(value, list) else [value]
    groups = [group if isinstance(group, list) else [group] for group in outer]
    if not groups or any(not group or not all(isinstance(alias, str) and normalize(alias)
                                             for alias in group) for group in groups):
        raise ValueError("Invalid answer groups")
    return groups


def token_f1(left, right):
    left, right = tokens(left), tokens(right)
    overlap = sum((Counter(left) & Counter(right)).values())
    return 2 * overlap / (len(left) + len(right)) if overlap else 0.0


def score(parts, groups):
    """Match answer parts one-to-one; penalise missing or extra parts."""
    if isinstance(parts, str):
        parts = [parts]
    if not parts:
        return {"exact_match": 0, "f1": 0.0, "correct": False}
    pred = [normalize(part) for part in parts]
    aliases = [{normalize(alias) for alias in group} for group in groups]
    matches = [[item in group for group in aliases] for item in pred]
    row_indices, group_indices = linear_sum_assignment(matches, maximize=True)
    exact = len(parts) == len(groups) and all(matches[i][j] for i, j in zip(row_indices, group_indices))
    matrix = [[max(token_f1(part, alias) for alias in group) for group in groups] for part in parts]
    row_indices, group_indices = linear_sum_assignment(matrix, maximize=True)
    total = sum(matrix[i][j] for i, j in zip(row_indices, group_indices))
    return {"exact_match": int(exact), "f1": total / max(len(parts), len(groups)), "correct": exact}


def summarize(rows):
    if not rows:
        raise ValueError("No evaluation records")
    answered = [row for row in rows if row["status"] == "answered"]
    correct = sum(row["correct"] for row in answered)
    total = len(rows)
    return {
        "n": total, "answered": len(answered), "correct": correct,
        "accuracy": correct / total, "exact_match": sum(row["exact_match"] for row in rows) / total,
        "token_f1": sum(row["f1"] for row in rows) / total,
        "coverage": len(answered) / total,
        "abstention_rate": sum(row["status"] == "abstained" for row in rows) / total,
        "malformed_rate": sum(row["status"] == "malformed" for row in rows) / total,
        "selective_risk": 1 - correct / len(answered) if answered else None,
    }
