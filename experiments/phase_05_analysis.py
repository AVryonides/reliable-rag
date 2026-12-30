"""Resample saved held-out outcomes. No model or threshold fitting is performed."""
import hashlib
import json
import random
from collections import Counter

import numpy as np

from src.cluster_stats import aggregate, comparator, estimates, interval, matched_random, question_weights
from src.dataset import ROOT
from src.heldout import POLICIES as FROZEN_POLICIES, atomic_json, checksum
from src.protocol import PHASE3_MANIFEST
from src.verification import decision

RESULTS = ROOT / "results"
POLICIES = ("B", "guard_only", "C", "D", "D_active")
PAIRS = (("C", "B"), ("C", "guard_only"), ("D", "C"), ("D_active", "D"))
SEED, RESAMPLES = 42, 10_000


def groups(rows):
    for family in ("refine", "fact"):
        subsets = ("primary", "unflagged") if family == "fact" else ("primary",)
        for subset in subsets:
            selected = [r for r in rows if r["family"] == family
                        and (subset == "primary" or not r["fact_flagged"])]
            for condition in sorted({r["condition"] for r in selected} - {"none"}):
                yield f"{family}/{subset}/{condition}", [r for r in selected if r["condition"] == condition]
            yield f"{family}/{subset}/all", [r for r in selected if r["condition"] != "none"]
    yield "pooled/primary/all", [r for r in rows if r["condition"] != "none"]


def cluster_inputs(rows):
    families = {r["question_id"]: r["family"] for r in rows}
    ids = sorted(families)
    return ids, question_weights(ids, families, RESAMPLES, SEED)


def summarize_samples(samples):
    return {metric: interval(value, samples[1][metric]) for metric, value in samples[0].items()}


def difference(new, old):
    return {metric: interval(value - old[0][metric], new[1][metric] - old[1][metric])
            for metric, value in new[0].items()}


def analysis(rows):
    output = {}
    closed = {r["question_id"]: r for r in rows if r["condition"] == "none"}
    for group, items in groups(rows):
        ids, weights = cluster_inputs(items)
        samples = {policy: aggregate(items, policy, ids, weights) for policy in POLICIES}
        result = {
            "questions": len(ids), "contexts": len(items),
            "policies": {p: summarize_samples(v) for p, v in samples.items()},
            "paired": {f"{new}-{old}": difference(samples[new], samples[old]) for new, old in PAIRS},
            "random": {p: {base: comparator(items, p, base, ids, weights) for base in ("B", "guard_only")}
                       for p in POLICIES if p != "B"},
        }
        if not group.startswith("pooled/"):
            a = aggregate([closed[key] for key in ids], "A", ids, weights, normalize_question=True)
            b = aggregate(items, "B", ids, weights, normalize_question=True)
            result["matched_A"] = summarize_samples(a)
            result["matched_B_minus_A"] = difference(b, a)
        output[group] = result
    return output


def curve(rows, grid, frozen):
    rag = [r for r in rows if r["condition"] != "none"]
    points = []
    for family in ("refine", "fact", "pooled"):
        items = [r for r in rag if family == "pooled" or r["family"] == family]
        strata = {}
        for i, row in enumerate(items):
            strata.setdefault((row["family"], row["condition"]), []).append(i)
        correct = np.array([r["correct"] for r in items])
        pools = {p: np.array([r["dispositions"][p] == "substantive" for r in items])
                 for p in ("B", "guard_only")}
        cutoffs = [(g["system"], g["support"], g["contradiction"], False) for g in grid]
        cutoffs += [(name, d["support"], d["contradiction"], True)
                    for name, d in frozen.items() if name != "guard_only"]
        cutoffs += [(name, None, None, True) for name in pools]
        for name, support, contradiction, marked in cutoffs:
            accepted = pools[name] if support is None else np.array([
                decision(r, r["scores"], support, contradiction) == "substantive" for r in items
            ])
            n = int(accepted.sum())
            risk = float(np.sum(accepted & ~correct) / n) if n else None
            expected = {}
            for pool, eligible in pools.items():
                counts = [(accepted[idx].sum(), eligible[idx].sum(), (eligible[idx] & ~correct[idx]).sum())
                          for idx in strata.values()]
                expected[pool] = (float(matched_random(counts))
                                  if n and np.all(accepted <= eligible) else None)
            points.append({"family": family, "policy": name, "support": support,
                           "contradiction": contradiction, "frozen": marked,
                           "coverage": n / len(items), "risk": risk, "random": expected})
    return points


def failure_samples(rows):
    cases = {
        "correct_rejected_support": lambda r: r["correct"] and r["dispositions"].get("C") == "rejected_support",
        "incorrect_accepted": lambda r: not r["correct"] and r["dispositions"].get("C") == "substantive",
        "correct_rejected_guard": lambda r: r["correct"] and r["dispositions"].get("guard_only") == "verification_invalid",
        "false_only_accepted_fake": lambda r: r["condition"] == "false_only" and r["fake_answer_match"]
                                             and r["dispositions"].get("C") == "substantive",
        "correct_evidence_high_contradiction": lambda r: r["condition"] in ("clean", "correct") and r["correct"]
                                                      and r["scores"].get("contradiction", 0) >= .8,
        "high_f1_exact_miss_candidates": lambda r: not r["correct"] and r["f1"] >= .65
                                                  and r["semantic_status"] == "substantive",
    }
    path = RESULTS / "phase_04_predictions.local.json"
    if not path.exists():
        print("Local predictions absent: skip source-text failure packets (no inference).")
        return
    raw = json.loads(path.read_text())["rows"]
    from src.dataset import config, load_rgb

    source, _, _ = load_rgb(config())
    result = {}
    for name, matches in cases.items():
        eligible = sorted((r for r in rows if matches(r)), key=lambda r: r["case_id"])
        rng = random.Random(f"{SEED}:phase05:{name}")
        reviewed = []
        for r in rng.sample(eligible, min(5, len(eligible))):
            pred = raw[r["case_id"]]
            ref = source[r["question_id"]]
            reviewed.append({**r, "question": ref["query"], "reference_aliases": ref["groups"],
                             "answer": pred["answer"], "claim": pred["claim"],
                             "evidence": pred["shown_documents"]})
        result[name] = {"eligible_cases": len(eligible), "sample": reviewed}
    atomic_json(RESULTS / "phase_05_failure_samples.local.json", result)


def run():
    path = RESULTS / "phase_04_outcomes.json"
    frozen = json.loads(path.read_text())
    rows = frozen["rows"]
    if (len(rows) != 700 or len({r["case_id"] for r in rows}) != 700
            or Counter(r["condition"] == "none" for r in rows) != {True: 150, False: 550}):
        raise ValueError("Incomplete outcome census")
    protocol = frozen["metadata"]["protocol"]
    if (protocol["policies"] != FROZEN_POLICIES
            or protocol["approved_inputs"]["data/phase_03_manifest.json"] != checksum(PHASE3_MANIFEST)):
        raise ValueError("Saved outcomes do not match the approved policies and manifest")
    manifest = json.loads(PHASE3_MANIFEST.read_text())
    expected = {f"{key}|{condition}": docs
                for split in ("refine_test", "fact_test") for key in manifest["splits"][split]
                for condition, docs in {"none": [], **manifest["evidence"][key]["contexts"]}.items()}
    if {r["case_id"]: r["document_ids"] for r in rows} != expected:
        raise ValueError("Unexpected held-out case or evidence")
    stats = analysis(rows)
    pooled = stats["pooled/primary/all"]
    checks = {
        "C_observed": pooled["policies"]["C"]["risk"]["estimate"],
        "overall_random_B": pooled["policies"]["B"]["risk"]["estimate"],
        "matched_random_B": pooled["random"]["C"]["B"]["expected_random_risk"]["estimate"],
        "matched_random_guard": pooled["random"]["C"]["guard_only"]["expected_random_risk"]["estimate"],
    }
    for value, reference in zip(checks.values(), (.3897, .4505, .4022, .3946)):
        if abs(value - reference) > .0001:
            raise ValueError(f"Random-comparator reproduction failed: {checks}")
    atomic_json(RESULTS / "phase_05_statistics.json", {
        "seed": SEED, "resamples": RESAMPLES, "method": "paired family-stratified question-cluster percentile",
        "outcomes_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "groups": stats, "checks": checks,
    })
    grid = json.loads((RESULTS / "phase_03_threshold_grid.json").read_text())
    curve_rows = curve(rows, grid, protocol["policies"])
    for row in curve_rows:
        if row["frozen"]:
            group = stats[f"{row['family']}/primary/all"]["policies"][row["policy"]]
            if (row["risk"], row["coverage"]) != (group["risk"]["estimate"], group["coverage"]["estimate"]):
                raise ValueError("Cached curve point does not reproduce frozen dispositions")
    atomic_json(RESULTS / "phase_05_risk_coverage.json", curve_rows)
    failure_samples(rows)
    print(checks)


if __name__ == "__main__":
    run()
