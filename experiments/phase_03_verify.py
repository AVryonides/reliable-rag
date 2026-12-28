"""Score frozen development predictions, select operating points and export review packets."""
import hashlib
import json
import math
import os
import random
import resource
import statistics
import time
from collections import Counter

from experiments.phase_03_generate import OUTPUT
from src.annotation import packets
from src.dataset import MANIFEST, ROOT, config, load_rgb
from src.evaluation import score, strict_tokens
from src.protocol import PHASE3_CONFIG, PHASE3_MANIFEST, development_ids, phase3_config
from src.thresholds import grid_search
from src.verification import LocalNLI, decision, verify_candidate


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def describe(values):
    values = sorted(values)
    if not values:
        return None
    return {"n": len(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "p95": values[math.ceil(.95 * len(values)) - 1], "min": values[0], "max": values[-1]}


def summarize(rows, states):
    accepted = [row for row, state in zip(rows, states) if state == "substantive"]
    correct = sum(row["correct"] for row in accepted)
    return {
        "counts": dict(Counter(states)), "n": len(rows), "correct": correct,
        "accuracy": correct / len(rows), "exact_match": correct / len(rows),
        "token_f1": sum(row["f1"] for row in accepted) / len(rows),
        "coverage": len(accepted) / len(rows),
        "selective_risk": 1 - correct / len(accepted) if accepted else None,
    }


def plot(grid, selected, baseline, target_risk):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(7.1, 4.7), layout="constrained")
    for system, color in (("C", "#1a5987"), ("D", "#ab4e30")):
        points = [row for row in grid if row["system"] == system and row["risk"] is not None]
        if points:
            axis.scatter([row["coverage"] for row in points], [row["risk"] for row in points],
                         s=15, alpha=.24, color=color)
            levels = sorted({row["coverage"] for row in points})
            envelope = [min(row["risk"] for row in points if row["coverage"] == level)
                        for level in levels]
            axis.plot(levels, envelope, color=color, linewidth=1.2, marker=".", markersize=3,
                      label=f"{system}: best grid risk by coverage")
        point = selected[system]["point"]
        if point:
            axis.scatter(point["coverage"], point["risk"], s=110, marker="D" if system == "C" else "o",
                         facecolors="none", edgecolors=color, linewidths=1.6, label=f"{system} selected")
    if baseline["selective_risk"] is not None:
        axis.axhline(baseline["selective_risk"], color="#555555", linestyle="--",
                     label="Matched-coverage random rejection (expected)")
        axis.scatter(baseline["coverage"], baseline["selective_risk"], marker="X", color="#222222",
                     s=65, label="B observed")
    axis.axhline(target_risk, color="#888888", linestyle=":",
                 label="Development risk target")
    axis.set(xlabel="Coverage (all B development contexts)", ylabel="Strict alias selective risk",
             xlim=(0, 1), ylim=(0, 1), title="Development risk–coverage")
    axis.legend(fontsize=8, loc="best")
    fig.savefig(ROOT / "figures/phase_03_risk_coverage.png", dpi=170)
    plt.close(fig)


def run():
    settings = phase3_config()
    base = json.loads(MANIFEST.read_text())
    manifest_bytes = PHASE3_MANIFEST.read_bytes()
    manifest = json.loads(manifest_bytes)
    ids = development_ids(manifest, base)
    model_config = config()
    model_config["generation"]["prompt_version"] = settings["prompt_version"]
    saved = json.loads(OUTPUT.read_text())
    fingerprint = {"manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                   "settings": model_config}
    if saved["fingerprint"] != fingerprint:
        raise ValueError("Prediction cache is stale")
    expected = {f"{key}|{condition}": (key, condition, docs)
                for key in ids for condition, docs in {"none": [], **manifest["evidence"][key]["contexts"]}.items()}
    if set(expected) != set(saved["rows"]):
        raise ValueError("Development predictions are incomplete or include unexpected splits")
    source_rows, source_passages, _ = load_rgb(model_config)
    for key, (question, condition, docs) in expected.items():
        row = saved["rows"][key]
        if (row["question_id"], row["condition"], row["document_ids"]) != (question, condition, docs):
            raise ValueError("Prediction evidence IDs do not match the manifest")
        if len(row["shown_documents"]) != len(docs) or len(row["removed_document_tokens"]) != len(docs):
            raise ValueError("Prediction lacks an exact visible document list")
        for doc, text, removed in zip(docs, row["shown_documents"], row["removed_document_tokens"]):
            if removed == 0 and text != source_passages[doc]:
                raise ValueError("Unclipped visible text does not match the pinned source")
        # Recompute the final strict metric from untouched predictions rather than trusting cached metrics.
        answer = row["answer"] if row["semantic_status"] == "substantive" else None
        row.update(score(answer, source_rows[question]["groups"], strict_tokens))
    all_rows = list(saved["rows"].values())
    candidates = [row for row in all_rows if row["system"] == "B"]
    start = time.perf_counter()
    verifier = LocalNLI(settings["nli"])
    load_seconds = time.perf_counter() - start
    # Warm up on synthetic material and verify only the premise is clipped.
    clip_check = verifier.batch_score([("Dublin is the capital of Ireland. " * 120,
                                         "Dublin is the capital of Ireland.")])[0]
    if clip_check["premise_tokens_removed"] <= 0:
        raise ValueError("Synthetic NLI truncation check did not truncate")
    verified = [verify_candidate(candidate, verifier.pairs) for candidate in candidates]
    grid, selected = grid_search(candidates, verified, settings["thresholds"])
    b_states = [row["semantic_status"] for row in candidates]
    baseline = summarize(candidates, b_states)
    substantive = [row for row in candidates if row["semantic_status"] == "substantive"]
    comparators = {}
    decisions = {"B": b_states}
    for system, selection in selected.items():
        point = selection["point"]
        if point is None:
            continue
        decisions[system] = [decision(row, item, point["support"], point["contradiction"])
                             for row, item in zip(candidates, verified)]
        rng = random.Random(f"{settings['seed']}:phase03:random:{system}")
        sample = rng.sample(substantive, point["accepted"])
        comparators[system] = {
            "accepted": len(sample), "expected_risk": baseline["selective_risk"],
            "seeded_draw_risk": sum(not row["correct"] for row in sample) / len(sample),
        }
    by_condition = {}
    for condition in sorted({row["condition"] for row in all_rows}):
        rows = [row for row in all_rows if row["condition"] == condition]
        candidate_indices = [i for i, row in enumerate(candidates) if row["condition"] == condition]
        by_condition[condition] = {
            "baseline": summarize(rows, [row["semantic_status"] for row in rows]),
            "legacy_exact_match": statistics.mean(row["legacy_metrics"]["exact_match"] for row in rows),
            "legacy_token_f1": statistics.mean(row["legacy_metrics"]["f1"] for row in rows),
            "policies": {name: summarize(rows, [states[i] for i in candidate_indices])
                         for name, states in decisions.items() if candidate_indices and name != "B"},
            "input_tokens": describe([row["input_tokens"] for row in rows]),
            "output_tokens": describe([row["output_tokens"] for row in rows]),
            "generator_seconds": describe([row["generation_seconds"] for row in rows if not row["generation_reused"]]),
            "baseline_seconds_profiled": describe([row["baseline_seconds"] for row in rows]),
        }
    scored = [item for item in verified if item["verification_status"] == "scored"]
    uncached = [item for item in scored if item["nli_new_pairs"] == len(item["passages"])]
    nli_by_condition = {
        condition: statistics.mean(item.get("nli_profiled_seconds", 0.0)
                                   for row, item in zip(candidates, verified) if row["condition"] == condition)
        for condition in by_condition if condition != "none"
    }
    summary = {
        "manifest_sha256": fingerprint["manifest_sha256"],
        "threshold_config_sha256": hashlib.sha256(PHASE3_CONFIG.read_bytes()).hexdigest(),
        "predictions_sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
        "labels": verifier.labels, "target": settings["thresholds"],
        "nli_settings": settings["nli"], "prompt_version": settings["prompt_version"],
        "baseline_A": by_condition["none"]["baseline"], "baseline_B": baseline,
        "policies": {system: summarize(candidates, states) for system, states in decisions.items()},
        "selected": selected, "random_rejection": comparators, "by_condition": by_condition,
        "verification_status": Counter(item["verification_status"] for item in verified),
        "invalid_reasons": Counter(item["reason"] for item in verified if "reason" in item),
        "timing": {
            "generator_saved_load_seconds": saved["cached_model_load_seconds"],
            "generator_peak_mlx_bytes": saved["peak_mlx_bytes"],
            "generator_peak_rss_bytes": saved["peak_rss_bytes"],
            "generation_reused": sum(row["generation_reused"] for row in all_rows),
            "generator_context_clipped": sum(any(row["removed_document_tokens"]) for row in all_rows),
            "verifier_load_seconds": load_seconds,
            "verifier_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "verifier_pair_requests": sum(len(item["passages"]) for item in scored),
            "verifier_unique_pairs": len(verifier.pairs.cache),
            "verifier_truncated_pairs": sum(item["premise_tokens_removed"] > 0
                                            for item in verifier.pairs.cache.values()),
            "verifier_total_uncached_batch_seconds": sum(item["nli_uncached_batch_seconds"] for item in scored),
            "verifier_uncached_context_seconds": describe([item["nli_uncached_batch_seconds"] for item in uncached]),
            "verifier_profiled_seconds_per_condition": nli_by_condition,
            "combined_profiled_B_context_seconds": describe([
                row["baseline_seconds"] + item.get("nli_profiled_seconds", 0.0)
                for row, item in zip(candidates, verified)
            ]),
            "synthetic_truncation_check": clip_check,
        },
    }
    # Measured component means, projected sequential work, with one NLI pass shared by C/D.
    totals = {}
    for name, count, conditions in (
        ("development", 30, ("clean", "noisy", "missing", "natural")),
        ("refine_heldout", 100, ("clean", "noisy", "missing", "natural")),
        ("fact_heldout", 50, ("correct", "conflicting", "false_only")),
    ):
        family = "fact" if name.startswith("fact") else "refine"
        a_mean = statistics.mean(row["baseline_seconds"] for row in all_rows
                                 if f":{family}:" in row["question_id"] and row["system"] == "A")
        baseline_total = count * (a_mean + sum(by_condition[c]["baseline_seconds_profiled"]["mean"]
                                               for c in conditions))
        totals[name] = {"baseline": baseline_total,
                        "shared_nli": count * sum(nli_by_condition[c] for c in conditions)}
    totals["development"]["baseline"] += sum(row["baseline_seconds"] for row in all_rows
                                             if ":fact:" in row["question_id"])
    totals["development"]["shared_nli"] += 10 * sum(nli_by_condition[c] for c in
                                                    ("correct", "conflicting", "false_only"))
    summary["projection_seconds"] = totals
    write_json(ROOT / "results/phase_03_threshold_grid.json", grid)
    write_json(ROOT / "results/phase_03_operating_points.json", summary)
    details = [{"question_id": row["question_id"], "condition": row["condition"],
                 "document_ids": row["document_ids"],
                 "strict_metrics": {field: row[field] for field in ("correct", "exact_match", "f1")},
                 **item,
                 "dispositions": {name: states[i] for name, states in decisions.items()}}
               for i, (row, item) in enumerate(zip(candidates, verified))]
    write_json(ROOT / "results/phase_03_verification.local.json", details)
    for name, items in packets(all_rows, source_rows, settings["annotation"], settings["seed"]).items():
        write_json(ROOT / f"results/phase_03_annotation_{name}.local.json", items)
    plot(grid, selected, baseline, settings["thresholds"]["max_selective_risk"])
    print(json.dumps({key: summary[key] for key in
                      ("baseline_A", "baseline_B", "selected", "timing", "projection_seconds")}, indent=2))


if __name__ == "__main__":
    run()
