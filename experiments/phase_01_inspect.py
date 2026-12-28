"""Audit the pinned RGB JSON Lines files without running inference."""
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def normalize(query):
    folded = unicodedata.normalize("NFKC", query).lower()
    return " ".join(re.sub(r"[^\w]+|_", " ", folded).split())


def describe(values):
    values = sorted(values)
    return {
        "n": len(values),
        "min": values[0],
        "median": values[math.ceil(0.5 * len(values)) - 1],
        "p95": values[math.ceil(0.95 * len(values)) - 1],
        "max": values[-1],
    }


def answer_groups(answer):
    groups = answer if isinstance(answer, list) else [answer]
    return [group if isinstance(group, list) else [group] for group in groups]


def nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def inspect(filename, evidence_fields):
    data = (RAW / filename).read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    fields = sorted({key for row in rows for key in row})
    query_ids = defaultdict(list)
    for row in rows:
        query_ids[normalize(row["query"])].append(row["id"])
    answers = [row["answer"] for row in rows]
    by_answer = [answer_groups(answer) for answer in answers]
    list_answers = [answer for answer in answers if isinstance(answer, list)]
    print(filename, len(data), hashlib.sha256(data).hexdigest())
    print("Records:", len(rows))
    print("Field types:", {key: Counter(type(row[key]).__name__ if key in row else "missing"
                                        for row in rows) for key in fields})
    print("Repeated IDs:", len(rows) - len({row["id"] for row in rows}))
    print("Blank queries:", len(query_ids.get("", [])))
    print("Repeated normalized queries (IDs):", [ids for ids in query_ids.values() if len(ids) > 1])
    print("Malformed answers:", sum(not groups or any(
        not aliases or not all(map(nonblank, aliases)) for aliases in groups
    ) for groups in by_answer))
    print("Multiple answer groups (IDs):",
          [row["id"] for row, groups in zip(rows, by_answer) if len(groups) > 1])
    print("Group counts:", describe(map(len, by_answer)))
    print("Aliases per group:", describe(len(aliases) for groups in by_answer for aliases in groups))
    print("Nested vs string groups:", Counter(
        type(group).__name__ for answer in list_answers for group in answer
    ))
    print("Rows with string groups in a list:",
          sum(any(isinstance(group, str) for group in answer) for answer in list_answers))
    for key in evidence_fields:
        passages_by_row = [row[key] for row in rows]
        word_counts = [len(doc.split()) for passages in passages_by_row
                       for doc in passages if nonblank(doc)]
        docs_per_row = describe(map(len, passages_by_row))
        print(key, "docs per row:", docs_per_row,
              "blank/non-string:", sum(map(len, passages_by_row)) - len(word_counts),
              "words per doc:", describe(word_counts))
    print("Rows with exact positive/negative overlap:",
          sum(bool(set(row["positive"]) & set(row["negative"])) for row in rows))
    print("Example:", {key: value for key, value in rows[0].items() if key not in evidence_fields})
    if "positive_wrong" in evidence_fields:
        print("Blank/non-string fake answers:", sum(not nonblank(row["fakeanswer"]) for row in rows))
        print("Rows with exact correct/false overlap:",
              sum(bool(set(row["positive"]) & set(row["positive_wrong"])) for row in rows))
        print("Rows with same positive/false counts:",
              sum(len(row["positive"]) == len(row["positive_wrong"]) for row in rows))
        print("Rows with at least one differing aligned pair:", sum(
            any(a != b for a, b in zip(row["positive"], row["positive_wrong"])) for row in rows
        ))
    return query_ids.keys()


if __name__ == "__main__":
    refine = inspect("en_refine.json", ("positive", "negative"))
    fact = inspect("en_fact.json", ("positive", "negative", "positive_wrong"))
    print("Exact normalized cross-file overlap:", sorted(refine & fact))
