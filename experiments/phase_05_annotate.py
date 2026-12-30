"""One-case-at-a-time local annotation; original packets are read-only."""
import argparse
import hashlib
import json

from src.annotation import GROUNDING, SEMANTIC
from src.dataset import ROOT
from src.heldout import atomic_json

RESULTS = ROOT / "results"
LABELS = {"grounding": GROUNDING, "semantic": SEMANTIC}


def load_task(kind, directory=RESULTS):
    packet = directory / f"phase_04_annotation_{kind}.local.json"
    content = packet.read_bytes()
    rows = json.loads(content)
    path = directory / f"phase_05_human_{kind}.local.json"
    fingerprint = hashlib.sha256(content).hexdigest()
    progress = json.loads(path.read_text()) if path.exists() else {"packet_sha256": fingerprint, "labels": {}}
    ids = {row["annotation_id"] for row in rows}
    if (progress["packet_sha256"] != fingerprint or len(ids) != len(rows)
            or not set(progress["labels"]) <= ids
            or any(entry["label"] not in LABELS[kind] for entry in progress["labels"].values())):
        raise ValueError("Progress does not match the original annotation packet")
    return rows, progress, path


def prompt_task(kind, revisit=None):
    rows, progress, path = load_task(kind)
    labels = progress["labels"]
    if revisit and not any(row["annotation_id"] == revisit for row in rows):
        raise ValueError("Unknown annotation ID in this task")
    pending = [row for row in rows if row["annotation_id"] == revisit or
               (revisit is None and row["annotation_id"] not in labels)]
    for row in pending:
        key = row["annotation_id"]
        print(f"\n--- {kind} {key} | {len(labels)}/{len(rows)} labelled ---")
        print(f"Question: {row['question']}\nAnswer: {row['answer'] or '(none)'}")
        if kind == "grounding":
            print(f"Claim: {row['claim'] or '(none)'}")
            for slot, text in enumerate(row["evidence"], 1):
                print(f"\nPassage {slot}: {text}")
        else:
            for index, aliases in enumerate(row["reference_answer_groups"], 1):
                print(f"Reference group {index}: " + " | ".join(aliases))
        print("   ".join(f"{i}: {label}" for i, label in enumerate(LABELS[kind], 1)))
        while True:
            choice = input("Select number; s skips; q saves and exits: ").strip().lower()
            if choice in ("q", "s") or choice in {str(i) for i in range(1, len(LABELS[kind]) + 1)}:
                break
        if choice == "q":
            return
        if choice == "s":
            continue
        rationale = ""
        while not rationale:
            rationale = input("Rationale (and passage slots for grounding): ").strip()
        labels[key] = {"label": LABELS[kind][int(choice) - 1], "rationale": rationale}
        atomic_json(path, progress)
    print(f"{kind}: {len(labels)}/{len(rows)} saved.")


def tally(entries, kind):
    counts = {label: sum(e == label for e in entries) for label in LABELS[kind]}
    assessed = (counts["correct"] + counts["incorrect"] if kind == "semantic"
                else len(entries) - counts["not_assessable"])
    positive = counts["correct" if kind == "semantic" else "supported"]
    return {"returned_in_sample": len(entries), "labels": counts, "assessable": assessed,
            "positive_rate_assessable": positive / assessed if assessed else None}


def summarize(directory=RESULTS):
    tasks = {kind: load_task(kind, directory) for kind in LABELS}
    # Enforce both independent passes before opening the private key.
    if any(len(rows) != len(progress["labels"]) for rows, progress, _ in tasks.values()):
        raise ValueError("Finish both human annotation passes before unmasking")
    mapping = json.loads((directory / "phase_04_annotation_private_key.local.json").read_text())
    outcomes = json.loads((directory / "phase_04_outcomes.json").read_text())["rows"]
    indexed = {r["case_id"]: r for r in outcomes}
    joined = {}
    for kind, (rows, progress, _) in tasks.items():
        labels = progress["labels"]
        relevant = {}
        for row in rows:
            key = row["annotation_id"]
            link = mapping[key]
            outcome = indexed[f"{link['question_id']}|{link['condition']}"]
            for policy, disposition in outcome["dispositions"].items():
                item = relevant.setdefault(policy, {"selected": 0, "returned": []})
                item["selected"] += 1
                if disposition == "substantive":
                    item["returned"].append(labels[key]["label"])
        joined[kind] = {"packet_count": len(rows),
                        "all_labels": tally([e["label"] for e in labels.values()], kind)["labels"],
                        "policies": {p: {"selected_in_sample": v["selected"],
                                         **tally(v["returned"], kind)} for p, v in relevant.items()}}
    atomic_json(directory / "phase_05_human_summary.local.json", joined)
    print(json.dumps(joined, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=(*LABELS, "summarize"))
    cli.add_argument("--revisit")
    args = cli.parse_args()
    if args.task == "summarize":
        try:
            summarize()
        except ValueError as error:
            cli.exit(1, f"{error}\n")
    else:
        try:
            prompt_task(args.task, args.revisit)
        except (KeyboardInterrupt, EOFError):
            print("\nExited. Previously completed labels are saved.")
