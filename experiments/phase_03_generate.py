"""Generate and checkpoint Phase 3 development predictions only."""
import hashlib
import json
import resource
import time

from src.baseline import LocalQwen, parse
from src.dataset import MANIFEST, ROOT, config, load_rgb, refine_pool
from src.evaluation import score, semantic_status, strict_tokens
from src.protocol import PHASE3_MANIFEST, development_ids, phase3_config
from src.retrieval import PooledBM25

OUTPUT = ROOT / "results/phase_03_predictions.local.json"


def prediction_inputs(manifest, ids):
    expected = {}
    for key in ids:
        contexts = manifest["evidence"][key]["contexts"]
        for condition, docs in {"none": [], **contexts}.items():
            expected[f"{key}|{condition}"] = (key, condition, docs)
    return expected


def generate():
    phase3 = phase3_config()
    base = json.loads(MANIFEST.read_text())
    manifest_bytes = PHASE3_MANIFEST.read_bytes()
    manifest = json.loads(manifest_bytes)
    ids = development_ids(manifest, base)
    settings = config()
    if (len(ids) != settings["splits"]["refine_dev"] + phase3["fact_dev_size"]
            or manifest["version"] != phase3["manifest_version"]
            or manifest["dataset_sha256"] != settings["dataset_sha256"]):
        raise ValueError("Incomplete or mismatched development manifest")
    settings["generation"]["prompt_version"] = phase3["prompt_version"]
    fingerprint = {
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "settings": settings,
    }
    rows, passages, sources = load_rgb(settings)
    retrieval = settings["retrieval"]
    bm25 = PooledBM25(refine_pool(passages, sources), retrieval["k1"], retrieval["b"])
    if OUTPUT.exists():
        saved = json.loads(OUTPUT.read_text())
        if saved["fingerprint"] != fingerprint:
            raise ValueError("Existing prediction cache belongs to a different protocol")
    else:
        saved = {"fingerprint": fingerprint, "rows": {}}

    expected = prediction_inputs(manifest, ids)
    if set(saved["rows"]) - set(expected):
        raise ValueError("Unexpected rows in development prediction cache")
    pending = {key: item for key, item in expected.items() if key not in saved["rows"]}
    if not pending:
        return
    start = time.perf_counter()
    model = LocalQwen(settings)
    saved["cached_model_load_seconds"] = time.perf_counter() - start
    model.run("A", "What is the capital of Ireland?", [])
    model.run("B", "What is the capital of Ireland?", ["Dublin is the capital of Ireland."])
    cache = {(r["question_id"], r["system"], tuple(r["document_ids"])): r
             for r in saved["rows"].values() if not r["generation_reused"]}
    for out_id, (key, condition, doc_ids) in pending.items():
        row = rows[key]
        start = time.perf_counter()
        if condition == "natural" and doc_ids != bm25.retrieve(row["query"], retrieval["top_k"]):
            raise ValueError("Natural retrieval did not reproduce")
        docs = [passages[doc_id] for doc_id in doc_ids]
        retrieval_seconds = time.perf_counter() - start
        system = "A" if condition == "none" else "B"
        cache_key = (key, system, tuple(doc_ids))
        reused = cache_key in cache
        if not reused:
            cache[cache_key] = model.run(system, row["query"], docs)
        result = cache[cache_key]
        parsed = parse(result["raw_output"], result["finish_reason"])
        semantic = semantic_status(parsed)
        answer = parsed.answer if semantic == "substantive" else None
        record = {
            **result, **score(answer, row["groups"], strict_tokens),
            "legacy_metrics": score(parsed.answer, row["groups"]),
            "semantic_status": semantic, "question_id": key, "condition": condition, "system": system,
            "document_ids": doc_ids, "retrieval_seconds": retrieval_seconds, "generation_reused": reused,
            "baseline_seconds": retrieval_seconds + result["inference_seconds"],
        }
        saved["rows"][out_id] = record
        saved["peak_mlx_bytes"] = max(saved.get("peak_mlx_bytes", 0), model.mx.get_peak_memory())
        saved["peak_rss_bytes"] = max(saved.get("peak_rss_bytes", 0),
                                      resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        temporary = OUTPUT.with_suffix(".tmp")
        temporary.write_text(json.dumps(saved, ensure_ascii=False))
        temporary.replace(OUTPUT)
        print(f"{len(saved['rows'])}/{len(expected)} {out_id} {semantic}", flush=True)


if __name__ == "__main__":
    generate()
