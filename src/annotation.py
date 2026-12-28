"""Reproducible blinded review packets and a separate adjudication summary."""
import random
from collections import defaultdict

GROUNDING = ("supported", "contradicted", "conflicting", "insufficient", "not_assessable")
SEMANTIC = ("correct", "incorrect", "ambiguous", "unassessable")


def packets(candidates, source_rows, settings, seed):
    strata = defaultdict(list)
    for candidate in candidates:
        family = candidate["question_id"].split(":")[1]
        strata[(family, candidate["condition"])].append(candidate)
    sampled = []
    for stratum, items in sorted(strata.items()):
        rng = random.Random(f"{seed}:phase03:annotation:{stratum}")
        ordered = sorted(items, key=lambda row: row["question_id"])
        sampled.extend(rng.sample(ordered, min(settings["per_dataset_condition"], len(ordered))))
    masking = random.Random(f"{seed}:phase03:annotation:order")
    masking.shuffle(sampled)
    grounding, semantic, key = [], [], {}
    for i, row in enumerate(sampled, 1):
        source = source_rows[row["question_id"]]
        base = {"annotation_id": f"p{i:03d}", "question": source["query"], "answer": row["answer"]}
        item = base["annotation_id"]
        key[item] = {field: row[field] for field in ("question_id", "system", "condition", "semantic_status")}
        semantic.append({**base, "reference_answer_groups": source["groups"], "label": None, "notes": None})
        if row["system"] == "B":
            grounding.append({**base, "claim": row["claim"], "evidence": row["shown_documents"],
                              "label": None, "answerability": None, "evidence_slots": [], "notes": None})
    return {"grounding": grounding, "semantic": semantic, "private_key": key}


def annotation_summary(labels, kind):
    allowed = {"semantic": SEMANTIC, "grounding": GROUNDING}[kind]
    if any(row["label"] is not None and row["label"] not in allowed for row in labels):
        raise ValueError("Unknown annotation label")
    if len({row["annotation_id"] for row in labels}) != len(labels):
        raise ValueError("Duplicate annotation IDs")
    counts = {label: sum(row["label"] == label for row in labels) for label in allowed}
    assessed = counts.get("correct", 0) + counts.get("incorrect", 0)
    return {"sample_size": len(labels), "labelled": sum(counts.values()), "counts": counts,
            "semantic_accuracy_assessable": counts["correct"] / assessed if assessed else None,
            "semantic_accuracy_denominator": assessed if kind == "semantic" else None}


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("grounding", "semantic"))
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    print(json.dumps(annotation_summary(json.loads(args.labels.read_text()), args.kind), indent=2))
