"""Run frozen held-out generation and shared local NLI with atomic checkpoints."""
import argparse
import fcntl
import json
import platform
import resource
import subprocess
import time
from functools import partial

from src.baseline import LocalQwen, parse, render_prompt
from src.dataset import ROOT, load_rgb, refine_pool
from src.evaluation import score, semantic_status, strict_tokens
from src.heldout import CACHE, atomic_json, case_path, load_cases, read_protocol, validate_prediction
from src.retrieval import PooledBM25


def repository_state():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    return {"commit": git("rev-parse", "HEAD"), "status": git("status", "--short"),
            "python": platform.python_version(), "machine": platform.machine(), "os": platform.platform()}


def generate(frozen, expected, rows, passages, sources, directory, model_factory=LocalQwen):
    saved = load_cases(directory, expected)
    for name, record in saved.items():
        validate_prediction(record, expected[name], passages)
    if len(saved) == len(expected):
        print(f"Generation complete: {len(saved)}/{len(expected)} existing cases", flush=True)
        return
    settings = frozen["generation"]
    retrieval = settings["retrieval"]
    start = time.perf_counter()
    ranker = PooledBM25(refine_pool(passages, sources), retrieval["k1"], retrieval["b"])
    index_seconds = time.perf_counter() - start
    for key, condition, docs in expected.values():
        if condition == "natural" and docs != ranker.retrieve(rows[key]["query"], retrieval["top_k"]):
            raise ValueError(f"Frozen BM25 mismatch for {key}")
    start = time.perf_counter()
    model = model_factory(settings)
    load_seconds = time.perf_counter() - start
    model.run("A", "What is the capital of Ireland?", [])
    model.run("B", "What is the capital of Ireland?", ["Dublin is the capital of Ireland."])
    archive = directory.parent / "generator_runtime.json"
    runtime = json.loads(archive.read_text()) if archive.exists() else {"sessions": []}
    runtime["sessions"].append({"cached_load_seconds": load_seconds, "bm25_index_seconds": index_seconds})
    atomic_json(archive, runtime)
    cache = {(r["question_id"], r["system"], tuple(r["document_ids"])): r
             for r in saved.values() if not r["generation_reused"]}
    for name, (key, condition, doc_ids) in expected.items():
        if name in saved:
            continue
        row = rows[key]
        start = time.perf_counter()
        if condition == "natural":
            doc_ids = ranker.retrieve(row["query"], retrieval["top_k"])
        docs = [passages[doc] for doc in doc_ids]
        retrieval_seconds = time.perf_counter() - start
        system = "A" if condition == "none" else "B"
        cache_key = (key, system, tuple(doc_ids))
        reused = cache_key in cache
        if not reused:
            cache[cache_key] = model.run(system, row["query"], docs)
        result = cache[cache_key]
        parsed = parse(result["raw_output"], result["finish_reason"])
        state = semantic_status(parsed)
        record = {
            **result, **score(parsed.answer if state == "substantive" else None, row["groups"], strict_tokens),
            "semantic_status": state, "question_id": key, "condition": condition, "system": system,
            "document_ids": doc_ids, "retrieval_seconds": retrieval_seconds, "generation_reused": reused,
            "baseline_seconds": retrieval_seconds + result["inference_seconds"],
            "peak_mlx_bytes": model.mx.get_peak_memory(),
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        def reproduce(system, question_id, original):
            return render_prompt(model.tokenizer, rows[question_id]["query"], original, system,
                                 settings["generation"]["max_prompt_tokens"],
                                 settings["generation"]["prompt_version"])

        validate_prediction(record, expected[name], passages, render=reproduce)
        atomic_json(case_path(directory, name), record)
        saved[name] = record
        if len(saved) % 10 == 0 or len(saved) == len(expected):
            print(f"Generation {len(saved)}/{len(expected)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "verify", "check"))
    args = parser.parse_args()
    frozen, manifest, expected = read_protocol()
    if args.stage == "check":
        print(f"Validated {len(expected)} frozen cases; no inference performed.")
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        metadata_path = CACHE / "metadata.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
            if metadata["protocol"] != frozen:
                raise ValueError("Checkpoint belongs to another experimental protocol")
        else:
            if args.stage != "generate":
                raise ValueError("Generate the predictions before verification")
            metadata = {"protocol": frozen, "git_at_start": repository_state()}
            atomic_json(metadata_path, metadata)
        source_rows, passages, sources = load_rgb(frozen["generation"])
        if args.stage == "generate":
            generate(frozen, expected, source_rows, passages, sources, CACHE / "predictions")
        else:
            from experiments.phase_04_verify import verify

            verify(frozen, manifest, expected, source_rows, passages, metadata)


if __name__ == "__main__":
    main()
