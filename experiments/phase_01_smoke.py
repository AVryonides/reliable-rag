"""Run one local-only smoke test per process, with no benchmark data."""
import argparse
import json
import resource
import statistics
import time
from pathlib import Path


def generator(path):
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    mx.reset_peak_memory()
    started = time.perf_counter()
    model, tokenizer = load(str(path))
    mx.synchronize()
    print("Load seconds:", time.perf_counter() - started, flush=True)
    prompts = [
        "What is the capital of Ireland? Answer in one sentence.",
        "Explain why the sky appears blue in two short sentences.",
        "List three simple ways to conserve water at home.",
    ]
    latencies = []
    for question in prompts:
        started = time.perf_counter()
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
        )
        chunks = []
        for response in stream_generate(
            model, tokenizer, prompt, max_tokens=64, sampler=make_sampler(temp=0)
        ):
            chunks.append(response.text)
        mx.synchronize()
        latency = time.perf_counter() - started
        latencies.append(latency)
        print(json.dumps({
            "question": question, "output": "".join(chunks), "seconds": latency,
            "prompt_tokens": response.prompt_tokens, "generated_tokens": response.generation_tokens,
            "prompt_tokens_per_second": response.prompt_tps,
            "generation_tokens_per_second": response.generation_tps,
            "stop": response.finish_reason,
        }), flush=True)
    print("Latency mean, median, nearest-rank p95:", statistics.mean(latencies),
          statistics.median(latencies), max(latencies))
    print("MLX allocator peak bytes:", mx.get_peak_memory())


def verifier(path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(4)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, use_safetensors=True
    ).eval()
    print("Load seconds:", time.perf_counter() - started)
    print("Label mapping:", model.config.id2label)
    pairs = [
        ("entailment", "The pharmacy closes at 6 p.m. on Mondays.",
         "The pharmacy closes at 6 p.m. on Mondays."),
        ("neutral", "The pharmacy closes at 6 p.m. on Mondays.",
         "The pharmacy sells reading glasses."),
        ("contradiction", "The pharmacy is closed every Sunday.",
         "The pharmacy is open on Sundays."),
    ]
    for expected, premise, claim in pairs:
        started = time.perf_counter()
        inputs = tokenizer(premise, claim, return_tensors="pt", truncation=True, max_length=512)
        with torch.inference_mode():
            scores = model(**inputs).logits.softmax(dim=-1)[0].tolist()
        print(json.dumps({
            "premise": premise, "claim": claim, "expected": expected,
            "scores": {model.config.id2label[i]: score for i, score in enumerate(scores)},
            "predicted": model.config.id2label[max(range(len(scores)), key=scores.__getitem__)],
            "seconds": time.perf_counter() - started,
        }), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", choices=["generator", "verifier"])
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    {"generator": generator, "verifier": verifier}[args.test](args.snapshot.resolve(strict=True))
    print("macOS process peak RSS bytes:", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
