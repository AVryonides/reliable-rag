"""Phase 3 split and evidence protocol; no held-out inference API."""
import hashlib
import json
import random

import yaml

from src.dataset import CONFIG, MANIFEST, ROOT, config, fact_candidates, load_rgb, question_key

PHASE3_CONFIG = CONFIG.with_name("phase_03.yaml")
PHASE3_MANIFEST = ROOT / "data/phase_03_manifest.json"


def phase3_config():
    return yaml.safe_load(PHASE3_CONFIG.read_text())


def fact_contexts(docs, indices, order):
    a, b, d = indices
    good, false, distractor = docs["positive"], docs["positive_wrong"], docs["negative"][d]
    conditions = {"correct": [good[a], good[b], distractor],
                  "conflicting": [good[a], false[b], distractor],
                  "false_only": [false[a], false[b], distractor]}
    return {name: [items[i] for i in order] for name, items in conditions.items()}


def build_manifest(settings, rows, passages, sources):
    base_bytes = MANIFEST.read_bytes()
    base = json.loads(base_bytes)
    review = json.loads(CONFIG.with_name("phase_02_review.json").read_text())["fact"]
    flags = json.loads(CONFIG.with_name("phase_03_fact_flags.json").read_text())
    splits = {name: ids.copy() for name, ids in base["splits"].items()}
    occupied = {question_key(rows[key]["query"]) for ids in splits.values() for key in ids}
    usable = []
    rejected = {}
    for key, indices in sorted(review.items()):
        if not isinstance(indices, list) or key in base["exclusions"] or key in splits["fact_test"]:
            continue
        doc = sources[key]
        a, b, d = indices
        pairs, distractors, reason = fact_candidates(rows[key], doc, passages)
        if key in flags:
            rejected[key] = "flagged_on_preinference_review"
        elif (reason or a == b or a not in pairs or b not in pairs or d not in distractors
              or len({doc[field][i] for field in ("positive", "positive_wrong") for i in (a, b)}) != 4):
            rejected[key] = "failed_eligibility_recheck"
        elif question_key(rows[key]["query"]) in occupied:
            rejected[key] = "duplicate_of_frozen_split"
        else:
            occupied.add(question_key(rows[key]["query"]))
            usable.append(key)
    rng = random.Random(f"{settings['seed']}:phase03:fact_dev")
    splits["fact_dev"] = rng.sample(usable, settings["fact_dev_size"])
    evidence = base["evidence"]
    for key in splits["fact_dev"] + splits["fact_test"]:
        order = [0, 1, 2]
        random.Random(f"{settings['seed']}:phase03:slots:{key}").shuffle(order)
        evidence[key] = {"source_indices": review[key], "slot_order": order,
                         "contexts": fact_contexts(sources[key], review[key], order)}
    return {"version": settings["manifest_version"], "seed": settings["seed"],
            "phase02_sha256": hashlib.sha256(base_bytes).hexdigest(),
            "dataset_revision": base["dataset_revision"], "dataset_sha256": base["dataset_sha256"],
            "splits": splits, "evidence": evidence, "fact_review_flags": flags,
            "fact_dev_eligible": usable, "fact_dev_exclusions": rejected}


def development_ids(manifest, base):
    splits = manifest["splits"]
    for name in ("refine_dev", "refine_test", "fact_test"):
        if splits[name] != base["splits"][name]:
            raise ValueError(f"Frozen split changed: {name}")
    all_ids = [key for ids in splits.values() for key in ids]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Overlapping development and held-out IDs")
    for name, family in (("refine_dev", "refine"), ("fact_dev", "fact")):
        if any(not key.startswith(f"rgb:{family}:") for key in splits[name]):
            raise ValueError(f"Unexpected family in {name}")
    return splits["refine_dev"] + splits["fact_dev"]


if __name__ == "__main__":
    settings = phase3_config()
    manifest = build_manifest(settings, *load_rgb(config()))
    development_ids(manifest, json.loads(MANIFEST.read_text()))
    PHASE3_MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print({name: len(items) for name, items in manifest["splits"].items()})
