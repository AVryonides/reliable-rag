"""Export only aggregate annotation counts and rates; do not modify local labels."""
import json
from collections import Counter

from experiments.phase_05_annotate import RESULTS, load_task, tally
from src.heldout import atomic_json


def aggregate_annotations(directory=RESULTS):
    tasks = {kind: load_task(kind, directory) for kind in ("grounding", "semantic")}
    if any(len(rows) != len(progress["labels"]) for rows, progress, _ in tasks.values()):
        raise ValueError("Both human annotation passes must be complete")
    mapping = json.loads((directory / "phase_04_annotation_private_key.local.json").read_text())
    outcomes = json.loads((directory / "phase_04_outcomes.json").read_text())["rows"]
    indexed = {r["case_id"]: r for r in outcomes}
    saved = json.loads((directory / "phase_05_human_summary.local.json").read_text())
    result = {}
    for kind, (rows, progress, _) in tasks.items():
        labels = progress["labels"]
        positive = "supported" if kind == "grounding" else "correct"
        all_labels = tally([entry["label"] for entry in labels.values()], kind)["labels"]
        policy_counts = saved[kind]["policies"]
        tallies = {policy: [] for policy in policy_counts}
        disagreements = {policy: Counter() for policy in policy_counts}
        selected = Counter()
        losses = Counter()
        for row in rows:
            key = row["annotation_id"]
            link = mapping[key]
            outcome = indexed[f"{link['question_id']}|{link['condition']}"]
            label = labels[key]["label"]
            for policy, disposition in outcome["dispositions"].items():
                selected[policy] += 1
                if disposition == "substantive":
                    tallies[policy].append(label)
                    if kind == "semantic":
                        if label == "correct" and not outcome["correct"]:
                            disagreements[policy]["strict_miss_semantic_correct"] += 1
                        if label == "incorrect" and outcome["correct"]:
                            disagreements[policy]["strict_match_semantic_incorrect"] += 1
                elif label == positive and outcome["dispositions"].get("B") == "substantive":
                    losses[policy] += 1
        policies = {}
        for policy, observed in policy_counts.items():
            summary = {"selected_in_sample": selected[policy], **tally(tallies[policy], kind)}
            if summary != observed:
                raise ValueError(f"{kind}: saved summary mismatch for {policy}")
            policies[policy] = {**summary, "coverage": summary["returned_in_sample"] / selected[policy],
                                "positive_lost_vs_B": losses[policy] if policy != "A" else None}
            if kind == "semantic":
                policies[policy]["disagreements"] = {
                    field: disagreements[policy][field] for field in
                    ("strict_miss_semantic_correct", "strict_match_semantic_incorrect")
                }
        if saved[kind]["all_labels"] != all_labels or saved[kind]["packet_count"] != len(rows):
            raise ValueError(f"{kind}: saved packet totals do not match")
        result[kind] = {"packet_count": len(rows), "all_labels": all_labels, "policies": policies}
    return result


if __name__ == "__main__":
    data = aggregate_annotations()
    atomic_json(RESULTS / "phase_06_annotation_aggregates.json", data)
    print(json.dumps(data, indent=2))
