"""Run a fixed development-only A/B pilot; no held-out inference entry point."""
import json
import statistics
import time
from collections import defaultdict

from src.baseline import LocalQwen
from src.dataset import MANIFEST, ROOT, config, load_rgb, refine_pool
from src.evaluation import score, summarize
from src.retrieval import PooledBM25

if __name__ == "__main__":
    settings = config()
    manifest = json.loads(MANIFEST.read_text())
    if (manifest["dataset_sha256"] != settings["dataset_sha256"]
            or manifest["dataset_revision"] != settings["dataset_revision"]
            or manifest["seed"] != settings["seed"]):
        raise ValueError("Manifest and configuration disagree; regenerate manifest")
    rows, passages, sources = load_rgb(settings)
    pool = refine_pool(passages, sources)
    retrieval = settings["retrieval"]
    start = time.perf_counter()
    bm25 = PooledBM25(pool, retrieval["k1"], retrieval["b"])
    index_seconds = time.perf_counter() - start
    start = time.perf_counter()
    generator = LocalQwen(settings)
    load_seconds = time.perf_counter() - start
    generator.run("A", "What is the capital of Ireland?", [])
    generator.run("B", "What is the capital of Ireland?", ["Dublin is the capital of Ireland."])
    results = defaultdict(list)
    inference_cache = {}
    output = ROOT / "results/phase_02_pilot.local.json"
    development = manifest["splits"]["refine_dev"]
    held_out = set(manifest["splits"]["refine_test"]) | set(manifest["splits"]["fact_test"])
    if held_out.intersection(development) or any(not key.startswith("rgb:refine:") for key in development):
        raise ValueError("Invalid pilot split")
    for key in development[:settings["pilot_questions"]]:
        row = rows[key]
        for condition in ("none", "clean", "noisy", "missing", "natural"):
            start = time.perf_counter()
            ids = [] if condition == "none" else manifest["evidence"][key]["contexts"][condition]
            if condition == "natural" and ids != bm25.retrieve(row["query"], retrieval["top_k"]):
                raise ValueError(f"{key}: natural retrieval did not reproduce")
            documents = [passages[doc] for doc in ids]
            retrieval_seconds = time.perf_counter() - start
            system = "A" if condition == "none" else "B"
            cache_key = (key, system, tuple(ids))
            reused = cache_key in inference_cache
            if not reused:
                inference_cache[cache_key] = generator.run(system, row["query"], documents)
            result = inference_cache[cache_key]
            metrics = score(result["answer"], row["groups"])
            results[condition].append({
                **result, **metrics, "question_id": key, "system": system, "condition": condition,
                "document_ids": ids, "retrieval_seconds": retrieval_seconds,
                "warm_end_to_end_seconds": retrieval_seconds + (0 if reused else result["inference_seconds"]),
                "reused_inference": reused,
            })
            print(key, condition, result["status"], result["input_tokens"], flush=True)
    summary = {condition: {**summarize(items), "mean_seconds": statistics.mean(
        row["warm_end_to_end_seconds"] for row in items)} for condition, items in results.items()}
    output.write_text(json.dumps({
        "exploratory": True, "config": settings, "index_seconds": index_seconds,
        "load_seconds": load_seconds, "summary": summary, "results": results,
    }, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
