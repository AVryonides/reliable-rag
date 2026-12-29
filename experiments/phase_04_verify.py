"""Score fixed candidates once, then export paired outcomes and unlabelled packets."""
import hashlib
import json
import resource
import time
from collections import Counter

from src.annotation import packets
from src.baseline import render_prompt
from src.dataset import ROOT, question_key
from src.evaluation import score, strict_tokens
from src.heldout import CACHE, atomic_json, case_path, checksum, load_cases, validate_prediction
from src.heldout_metrics import describe, dispositions, summarize
from src.verification import LocalNLI, aggregate, verify_candidate

RESULTS = ROOT / "results"


def prediction_digest(row):
    payload = json.dumps(row, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def validate_verified(candidate, record):
    if record["candidate_sha256"] != prediction_digest(candidate):
        raise ValueError("NLI checkpoint refers to different candidate or visible evidence")
    verified = record["scores"]
    if verified["verification_status"] == "scored":
        if len(verified["passages"]) != len(candidate["shown_documents"]):
            raise ValueError("Wrong number of passage-level scores")
        if aggregate(verified["passages"]) != (verified["support"], verified["contradiction"]):
            raise ValueError("Aggregates do not match passage-level scores")
    elif verified["passages"] or verified["verification_status"] not in ("invalid", "preserved"):
        raise ValueError("Unexpected verification checkpoint")
    if (verified["verification_status"] == "preserved") != (candidate["semantic_status"] != "substantive"):
        raise ValueError("Verification did not preserve the B response class")


def score_cases(settings, candidates, directory, model_factory=LocalNLI):
    saved = load_cases(directory, candidates)
    for name, record in saved.items():
        validate_verified(candidates[name], record)
    if len(saved) == len(candidates):
        print(f"Verification complete: {len(saved)}/{len(candidates)} existing cases", flush=True)
        return saved
    start = time.perf_counter()
    verifier = model_factory(settings)
    load_seconds = time.perf_counter() - start
    verifier.batch_score([("Dublin is the capital of Ireland.", "Dublin is Ireland's capital.")])
    for name, record in saved.items():
        for doc, score_row in zip(candidates[name]["shown_documents"], record["scores"]["passages"]):
            verifier.pairs.cache[(doc, candidates[name]["claim"])] = score_row
    runtime_file = directory.parent / "verifier_runtime.json"
    runtime = json.loads(runtime_file.read_text()) if runtime_file.exists() else {"sessions": []}
    runtime["sessions"].append({"cached_load_seconds": load_seconds, "labels": verifier.labels})
    atomic_json(runtime_file, runtime)
    for name, candidate in candidates.items():
        if name in saved:
            continue
        start = time.perf_counter()
        verified = verify_candidate(candidate, verifier.pairs)
        record = {"candidate_sha256": prediction_digest(candidate), "scores": verified,
                  "verification_wall_seconds": time.perf_counter() - start,
                  "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        validate_verified(candidate, record)
        atomic_json(case_path(directory, name), record)
        saved[name] = record
        if len(saved) % 25 == 0 or len(saved) == len(candidates):
            print(f"Verification {len(saved)}/{len(candidates)}", flush=True)
    return saved


def outcome(case_id, row, verifier_record, family, source, flags, policies):
    verified = verifier_record["scores"] if verifier_record else {}
    states = dispositions(row, verified, policies) if verifier_record else {"A": row["semantic_status"]}
    wall = verifier_record["verification_wall_seconds"] if verifier_record else 0.0
    guard = max(0.0, wall - verified.get("nli_uncached_batch_seconds", 0.0))
    profile = wall - verified.get("nli_uncached_batch_seconds", 0.0) + verified.get("nli_profiled_seconds", 0.0)
    overhead = {name: guard if name == "guard_only" else profile
                for name in states if name not in ("A", "B")}
    return {
        "case_id": case_id, "question_id": row["question_id"], "family": family,
        "condition": row["condition"], "candidate_sha256": prediction_digest(row),
        "document_ids": row["document_ids"], "structural_status": row["status"],
        "semantic_status": row["semantic_status"], "dispositions": states,
        "correct": row["correct"], "exact_match": row["exact_match"], "f1": row["f1"],
        "fake_answer_match": family == "fact" and score(
            row["answer"] if row["semantic_status"] == "substantive" else None,
            [[source["fakeanswer"]]], strict_tokens
        )["correct"],
        "fact_flagged": row["question_id"] in flags,
        "scores": verified, "generation_reused": row["generation_reused"],
        "generation_seconds": row["generation_seconds"], "baseline_seconds": row["baseline_seconds"],
        "retrieval_seconds": row["retrieval_seconds"], "input_tokens": row["input_tokens"],
        "output_tokens": row["output_tokens"], "generator_removed_tokens": row["removed_document_tokens"],
        "measured_verification_wall_seconds": wall if verifier_record else None,
        "latency_seconds": {name: row["baseline_seconds"] + overhead.get(name, 0.0) for name in states},
        "overhead_seconds": overhead,
    }


def metric_groups(outcomes, seed):
    groups = {}
    for family, subset, flagged_included in (("refine", "primary", True), ("fact", "primary", True),
                                             ("fact", "unflagged", False)):
        rows = [r for r in outcomes if r["family"] == family and (flagged_included or not r["fact_flagged"])]
        for condition in sorted({r["condition"] for r in rows}):
            items = [r for r in rows if r["condition"] == condition]
            key = f"{family}/{subset}/{condition}"
            groups[key] = {name: summarize(items, name, seed, key) for name in items[0]["dispositions"]}
        items = [r for r in rows if r["condition"] != "none"]
        key = f"{family}/{subset}/all_B_contexts"
        groups[key] = {name: summarize(items, name, seed, key) for name in items[0]["dispositions"]}
    return groups


def verify(frozen, manifest, expected, source_rows, passages, metadata):
    preds = load_cases(CACHE / "predictions", expected, require_complete=True)
    heldout = {question for question, _, _ in expected.values()}
    dev = manifest["splits"]["refine_dev"] + manifest["splits"]["fact_dev"]
    heldout_queries = {question_key(source_rows[key]["query"]) for key in heldout}
    if heldout_queries.intersection(question_key(source_rows[key]["query"]) for key in dev):
        raise ValueError("Normalized held-out and development queries overlap")
    reproduce = None
    settings = frozen["generation"]
    if any(any(row["removed_document_tokens"]) for row in preds.values()):
        from mlx_lm.utils import load_tokenizer

        model_key = "models--" + settings["model"].replace("/", "--")
        snapshot = (ROOT / ".cache/huggingface/hub" / model_key / "snapshots"
                    / settings["model_revision"]).resolve(strict=True)
        eos = json.loads((snapshot / "config.json").read_text()).get("eos_token_id")
        tokenizer = load_tokenizer(snapshot, eos_token_ids=eos)

        def reproduce(system, question_id, original):
            return render_prompt(tokenizer, source_rows[question_id]["query"], original, system,
                                 settings["generation"]["max_prompt_tokens"],
                                 settings["generation"]["prompt_version"])

    for name, row in preds.items():
        validate_prediction(row, expected[name], passages, render=reproduce)
    metadata = {**metadata, "verification_export_code_sha256": {name: checksum(ROOT / name) for name in (
        "experiments/phase_04_verify.py", "src/heldout_metrics.py", "src/annotation.py",
    )}}
    candidates = {name: row for name, row in preds.items() if row["system"] == "B"}
    verified = score_cases(frozen["nli"], candidates, CACHE / "verification")
    scores = [item["scores"] for item in verified.values()]
    flags = manifest["fact_review_flags"]
    outcomes = [outcome(name, row, verified.get(name), row["question_id"].split(":")[1],
                        source_rows[row["question_id"]], flags, frozen["policies"]) for name, row in preds.items()]
    if len({r["case_id"] for r in outcomes}) != len(expected):
        raise ValueError("Outcome set is incomplete")
    # Keep exact generator-visible source text in ignored local outputs only.
    atomic_json(RESULTS / "phase_04_predictions.local.json", {"metadata": metadata, "rows": preds})
    atomic_json(RESULTS / "phase_04_verification.local.json", {"metadata": metadata, "rows": verified})
    atomic_json(RESULTS / "phase_04_outcomes.json", {"metadata": metadata, "rows": outcomes})

    for name, items in packets(list(preds.values()), source_rows, frozen["annotation"], frozen["seed"]).items():
        packet = RESULTS / f"phase_04_annotation_{name}.local.json"
        if not packet.exists():
            atomic_json(packet, items)

    new_pairs = sum(item.get("nli_new_pairs", 0) for item in scores)
    pair_requests = sum(len(item["passages"]) for item in scores)
    stats = {
        "metadata": metadata, "cases": Counter(row["system"] for row in preds.values()),
        "generation_reused": sum(row["generation_reused"] for row in preds.values()),
        "baseline_dispositions": Counter(row["semantic_status"] for row in preds.values()),
        "generator_finish_reasons": Counter(row["finish_reason"] for row in preds.values()),
        "verification_dispositions": Counter(item["verification_status"] for item in scores),
        "verification_invalid_reasons": Counter(item["reason"] for item in scores if "reason" in item),
        "generator_clipped_contexts": sum(any(row["removed_document_tokens"]) for row in preds.values()),
        "nli_truncated_pair_requests": sum(p["premise_tokens_removed"] > 0
                                           for item in scores for p in item["passages"]),
        "nli_pair_requests": pair_requests, "nli_unique_pairs_computed": new_pairs,
        "nli_cache_hits": pair_requests - new_pairs,
        "generation_seconds": {system: describe(row["generation_seconds"] for row in preds.values()
                                                 if row["system"] == system and not row["generation_reused"])
                               for system in ("A", "B")},
        "actual_generator_seconds_sum": sum(row["generation_seconds"] for row in preds.values()
                                            if not row["generation_reused"]),
        "nli_wall_seconds_sum": sum(item["verification_wall_seconds"] for item in verified.values()),
        "nli_uncached_batch_seconds_sum": sum(item.get("nli_uncached_batch_seconds", 0) for item in scores),
        "nli_all_miss_context_seconds": describe(item["nli_uncached_batch_seconds"] for item in scores
            if item["verification_status"] == "scored" and item["nli_new_pairs"] == len(item["passages"])),
        "natural_bm25_seconds": describe(row["retrieval_seconds"] for row in preds.values()
                                         if row["condition"] == "natural"),
        "generator_peak_mlx_bytes": max(row["peak_mlx_bytes"] for row in preds.values()),
        "generator_peak_rss_bytes": max(row["peak_rss_bytes"] for row in preds.values()),
        "verifier_peak_rss_bytes": max(row["peak_rss_bytes"] for row in verified.values()),
        "generator_runtime": json.loads((CACHE / "generator_runtime.json").read_text()),
        "verifier_runtime": json.loads((CACHE / "verifier_runtime.json").read_text()),
        "metrics": metric_groups(outcomes, frozen["seed"]),
    }
    atomic_json(RESULTS / "phase_04_metrics.json", stats)
    print(f"Exported {len(outcomes)} paired held-out cases", flush=True)
