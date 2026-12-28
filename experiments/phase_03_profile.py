"""Measure serial B+C/D wall time on two fixed development contexts only."""
import hashlib
import json
import resource
import time

from experiments.phase_03_generate import OUTPUT
from src.baseline import LocalQwen, parse
from src.dataset import MANIFEST, ROOT, config, load_rgb, refine_pool
from src.evaluation import semantic_status
from src.protocol import PHASE3_MANIFEST, development_ids, phase3_config
from src.retrieval import PooledBM25
from src.verification import LocalNLI, decision, verify_candidate


def run():
    manifest_bytes = PHASE3_MANIFEST.read_bytes()
    manifest = json.loads(manifest_bytes)
    development_ids(manifest, json.loads(MANIFEST.read_text()))
    phase3 = phase3_config()
    settings = config()
    settings["generation"]["prompt_version"] = phase3["prompt_version"]
    rows, passages, sources = load_rgb(settings)
    retrieval = settings["retrieval"]
    bm25 = PooledBM25(refine_pool(passages, sources), retrieval["k1"], retrieval["b"])
    summary = json.loads((ROOT / "results/phase_03_operating_points.json").read_text())
    saved = OUTPUT.read_bytes()
    if (summary["predictions_sha256"] != hashlib.sha256(saved).hexdigest()
            or summary["manifest_sha256"] != hashlib.sha256(manifest_bytes).hexdigest()):
        raise ValueError("Frozen operating points do not match current predictions and manifest")
    frozen = summary["selected"]
    predictions = json.loads(saved)["rows"]

    generator = LocalQwen(settings)
    verifier = LocalNLI(phase3["nli"])
    generator.run("B", "What is the capital of Ireland?", ["Dublin is the capital of Ireland."])
    verifier.batch_score([("Dublin is Ireland's capital.", "Dublin is the capital of Ireland.")])
    probes = []
    for split, condition in (("refine_dev", "natural"), ("fact_dev", "correct")):
        key = manifest["splits"][split][0]
        question = rows[key]["query"]
        doc_ids = manifest["evidence"][key]["contexts"][condition]
        started = time.perf_counter()
        if condition == "natural" and bm25.retrieve(question, retrieval["top_k"]) != doc_ids:
            raise ValueError("Natural retrieval did not reproduce")
        docs = [passages[doc_id] for doc_id in doc_ids]
        after_retrieval = time.perf_counter()
        row = generator.run("B", question, docs)
        parsed = parse(row["raw_output"], row["finish_reason"])
        row["semantic_status"] = semantic_status(parsed)
        after_generation = time.perf_counter()
        scores = verify_candidate(row, verifier.pairs)
        dispositions = {name: decision(row, scores, point["support"], point["contradiction"])
                        for name, result in frozen.items() if (point := result["point"]) is not None}
        finished = time.perf_counter()
        probes.append({
            "question_id": key, "condition": condition, "dispositions": dispositions,
            "matches_frozen_raw_output": row["raw_output"] == predictions[f"{key}|{condition}"]["raw_output"],
            "retrieval_seconds": after_retrieval - started,
            "baseline_model_seconds": after_generation - after_retrieval,
            "verification_and_gate_seconds": finished - after_generation,
            "wall_seconds": finished - started, "verification_status": scores["verification_status"],
        })
    output = {"probes": probes, "peak_mlx_bytes": generator.mx.get_peak_memory(),
              "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (ROOT / "results/phase_03_end_to_end.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    run()
