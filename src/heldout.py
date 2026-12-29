"""Frozen experimental plan and atomic case checkpoints."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml

from experiments.phase_03_generate import prediction_inputs
from src.baseline import PROMPTS, parse
from src.dataset import CONFIG, MANIFEST, ROOT, config
from src.evaluation import semantic_status
from src.protocol import PHASE3_MANIFEST, development_ids, phase3_config

PHASE4_CONFIG = CONFIG.with_name("phase_04.yaml")
CACHE = ROOT / ".cache/phase_04"
CONDITIONS = {
    "refine_test": {"clean", "noisy", "missing", "natural"},
    "fact_test": {"correct", "conflicting", "false_only"},
}
POLICIES = {
    "C": {"support": .30, "contradiction": None},
    "D": {"support": .30, "contradiction": 1.0},
    "guard_only": {"support": None, "contradiction": None},
    "D_active": {"support": .30, "contradiction": .80},
}


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_protocol():
    plan = yaml.safe_load(PHASE4_CONFIG.read_text())
    for name, digest in plan["checksums"].items():
        if checksum(ROOT / name) != digest:
            raise ValueError(f"Frozen input checksum mismatch: {name}")
    phase3 = phase3_config()
    approved = json.loads((ROOT / "results/phase_03_operating_points.json").read_text())
    dev_predictions = ROOT / "results/phase_03_predictions.local.json"
    if dev_predictions.exists() and checksum(dev_predictions) != approved["predictions_sha256"]:
        raise ValueError("Approved development predictions checksum mismatch")
    if (approved["manifest_sha256"] != checksum(PHASE3_MANIFEST)
            or approved["threshold_config_sha256"] != plan["checksums"]["configs/phase_03.yaml"]):
        raise ValueError("Development operating points do not match approved inputs")
    if plan["policies"] != POLICIES:
        raise ValueError("Frozen policies changed")
    for name in ("C", "D"):
        selected = approved["selected"][name]
        actual = {field: selected["point"][field] for field in ("support", "contradiction")}
        if selected["target_met"] or actual != POLICIES[name]:
            raise ValueError(f"Original development result changed: {name}")
    manifest = json.loads(PHASE3_MANIFEST.read_text())
    expected = heldout_cases(manifest, json.loads(MANIFEST.read_text()), plan["counts"])
    settings = config()
    if any(manifest[field] != settings[field] for field in ("dataset_revision", "dataset_sha256")):
        raise ValueError("Manifest dataset pins mismatch")
    settings["generation"]["prompt_version"] = phase3["prompt_version"]
    frozen = {
        "config_sha256": checksum(PHASE4_CONFIG), "approved_inputs": plan["checksums"],
        "development_predictions_sha256": approved["predictions_sha256"],
        "generation": settings, "prompts": PROMPTS[phase3["prompt_version"]], "nli": phase3["nli"],
        "policies": plan["policies"], "seed": plan["seed"], "annotation": plan["annotation"],
        "counts": plan["counts"], "development_target_met": False,
        "code_sha256": {name: checksum(ROOT / name) for name in (
            "src/baseline.py", "src/evaluation.py", "src/dataset.py", "src/retrieval.py",
            "src/verification.py", "src/heldout.py", "experiments/phase_04_run.py",
        )},
    }
    return frozen, manifest, expected


def heldout_cases(manifest, base, counts):
    dev = set(development_ids(manifest, base))
    ids = []
    for split, expected_conditions in CONDITIONS.items():
        group = manifest["splits"][split]
        family = split.split("_")[0]
        if len(group) != counts[split] or dev.intersection(group):
            raise ValueError(f"Invalid held-out split: {split}")
        for key in group:
            contexts = manifest["evidence"][key]["contexts"]
            if not key.startswith(f"rgb:{family}:") or set(contexts) != expected_conditions:
                raise ValueError(f"Unexpected family or conditions for {key}")
            if any(len(docs) != 3 or len(set(docs)) != 3 for docs in contexts.values()):
                raise ValueError(f"Invalid evidence identifiers for {key}")
        ids.extend(group)
    unflagged = set(manifest["splits"]["fact_test"]) - set(manifest["fact_review_flags"])
    if len(unflagged) != counts["fact_unflagged"]:
        raise ValueError("Frozen sensitivity subset changed")
    expected = prediction_inputs(manifest, ids)
    observed = Counter("A" if condition == "none" else "B" for _, condition, _ in expected.values())
    if observed != {name: counts[name] for name in ("A", "B")}:
        raise ValueError("Unexpected nominal case counts")
    return expected


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(".tmp")
    with scratch.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, allow_nan=False)
        handle.write("\n")
    scratch.replace(path)


def case_path(directory, key):
    return directory / (key.replace(":", "_").replace("|", "_") + ".json")


def load_cases(directory, expected, require_complete=False):
    keys = {case_path(directory, key): key for key in expected}
    files = set(directory.glob("*.json"))
    if files - keys.keys() or (require_complete and files != keys.keys()):
        raise ValueError(f"Unexpected or missing checkpoint cases in {directory.name}")
    return {key: json.loads(path.read_text()) for path, key in keys.items() if path in files}


def validate_prediction(record, case, passages, render=None):
    key, condition, docs = case
    system = "A" if not docs else "B"
    if (record["question_id"], record["condition"], record["document_ids"], record["system"]) != (
        key, condition, docs, system
    ):
        raise ValueError("Checkpoint does not match frozen case")
    original = [passages[doc_id] for doc_id in docs]
    visible, removed = record["shown_documents"], record["removed_document_tokens"]
    if len(visible) != len(original) or len(removed) != len(original):
        raise ValueError("Evidence slots differ")
    if not any(removed):
        if visible != original:
            raise ValueError("Visible evidence does not match pinned source")
    elif render is not None:
        token_ids, full, cuts, rendered = render(system, key, original)
        if (len(token_ids), full, cuts, rendered) != (
            record["input_tokens"], record["untruncated_input_tokens"], removed, visible
        ):
            raise ValueError("Clipped evidence does not reproduce")
    parsed = parse(record["raw_output"], record["finish_reason"])
    if (parsed.status, parsed.answer, parsed.claim, semantic_status(parsed)) != (
        record["status"], record["answer"], record["claim"], record["semantic_status"]
    ):
        raise ValueError("Checkpoint parse does not reproduce")
