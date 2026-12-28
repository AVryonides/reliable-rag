# Phase 1 — Local setup, RGB audit and feasibility

28 December 2026 · *Evidence Verification and Selective Abstention for Reliable Retrieval-Augmented Language Models*

## Environment and reproduction

Apple M3 (ARM64), 16 GiB unified memory; macOS 27.2.1 (26B131); 157 GiB available at inspection. The repository began as a scaffold on `main` tracking `origin/main`, with empty README and requirements files. The first sandboxed Git invocation hit the macOS developer-tools shim; the installed Homebrew Git worked outside that sandbox. No remote writes were made.

Homebrew Python 3.11 and 3.14 were installed. VS Code initially created an unused `.venv` with 3.14.5; the verified project runtime is **native Python 3.11.15** in **`.venv-phase1`**, chosen for binary-wheel availability. No global dependencies were installed. [requirements.txt](../requirements.txt) records the full installed snapshot, including transitive dependencies and packaging tools.

| Component | Installed versions |
|---|---|
| Inference | MLX 0.33.0, mlx-metal 0.33.0, mlx-lm 0.32.2, PyTorch 2.16.0, Transformers 5.27.1 |
| Model I/O | huggingface-hub 2.8.0, tokenizers 0.23.3, SentencePiece 0.2.3, safetensors 0.8.0 |
| Retrieval and statistics | rank-bm25 0.2.2, NumPy 2.4.6, Pandas 3.1.2, SciPy 1.17.1 |
| Plotting and tooling | Matplotlib 3.11.2, Seaborn 0.13.2, Pytest 9.2.0, PyYAML 6.0.5, pip 26.1.2 |

```sh
/opt/homebrew/bin/python3.11 -m venv .venv-phase1
.venv-phase1/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv-phase1/bin/python -m pip check
.venv-phase1/bin/python experiments/phase_01_inspect.py
```

`pip check` passed. VS Code was switched to the verified Python 3.11 environment. Imports for the listed direct dependencies succeeded; the MLX GPU smoke operation summed 0 through 9 and returned 45. PyTorch reported MPS available; the verifier was deliberately tested on CPU.

## RGB provenance

Chen et al., *Benchmarking Large Language Models in Retrieval-Augmented Generation*, [arXiv:2309.01431](https://arxiv.org/abs/2309.01431), [official RGB repository](https://github.com/chen700564/RGB). Files were fetched from commit `65ec39e40e7dc9abb50e9bf1b4f32be3f6f16615` using `curl -fLsS` to ignored `data/raw/`. The pinned [LICENSE.txt](https://raw.githubusercontent.com/chen700564/RGB/65ec39e40e7dc9abb50e9bf1b4f32be3f6f16615/LICENSE.txt) is CC BY-NC-SA 4.0; it was saved alongside the files. Retain attribution and licence, and apply applicable noncommercial and share-alike terms if sharing licensed material or adaptations. Raw data is not redistributed here.

| Pinned source | Bytes | SHA-256 |
|---|---:|---|
| [en_refine.json](https://raw.githubusercontent.com/chen700564/RGB/65ec39e40e7dc9abb50e9bf1b4f32be3f6f16615/data/en_refine.json) | 7,229,738 | `1be6ec4b85364b5590c7683ed4df8d47535ae21bc021bbcd3f44a71579f64bcb` |
| [en_fact.json](https://raw.githubusercontent.com/chen700564/RGB/65ec39e40e7dc9abb50e9bf1b4f32be3f6f16615/data/en_fact.json) | 241,320 | `92f4b2330ee407f74fbd923197028ef5140cfbc1f4b4092efec2d4d10ae6c9e5` |

## Dataset findings

Despite the extension, both files are JSON Lines: **300 refine and 100 fact records**. Both contain integer IDs, string queries and flat string lists `positive`/`negative`. Refine has no counterfactual field. Fact adds `fakeanswer` (string) and `positive_wrong` (flat string list).

- **Refine answers:** Every answer is an outer list of 1–6 required answer groups (319 total); 227 groups are singleton strings and 92 are lists of interchangeable strings. There are 12 multi-group questions. For example, ID 0 asks when the Carole King/James Taylor concert film premiered; its one group includes “January 2 2022” and “Jan 2, 2022”. A multi-group record lists Lawrence Williams, Ralph Long Jr., Ford Greene and Ronald Yancey as separate items. The pinned upstream [evaluation code](https://github.com/chen700564/RGB/blob/65ec39e40e7dc9abb50e9bf1b4f32be3f6f16615/evalue.py) scores each outer group separately and uses any inner alias. Its substring matcher is not our proposed normalised exact match.
- **Fact answers:** 72 plain strings and 28 single nested alias groups (6–8 spellings each). Field excerpt, ID 0: “Super Bowl 2021 location”; answer “Tampa, Florida”; fake answer “Glendale, Arizona”. The corresponding correct and altered snippets describe the same event with the location changed.
- **Integrity and overlap:** All records parsed, required fields used consistent top-level shapes, no blank queries/answers/passages or duplicate IDs within a file. After NFKC, case normalisation and punctuation folding: no duplicate refine questions, one duplicate fact pair (IDs 22 and 46), and no exact cross-file query matches. IDs are file-local; near-duplicates and shared facts have not been adjudicated. No within-record exact positive/negative text overlap. Two fact rows have exact text overlap between correct and false lists; all 100 have an aligned pair with differing text. Text difference alone does not establish a valid contradiction.

Document length is whitespace-delimited words, not model tokens. Percentiles use nearest rank.

| File / evidence field | Total | Docs per row min / median / p95 / max | Words per doc min / median / p95 / max |
|---|---:|---:|---:|
| Refine positive | 2,513 | 5 / 7 / 15 / 29 | 10 / 193 / 238 / 257 |
| Refine negative | 5,463 | 5 / 17 / 29 / 36 | 1 / 188 / 239 / 274 |
| Fact positive | 395 | 1 / 3 / 8 / 9 | 11 / 27 / 32 / 35 |
| Fact positive_wrong | 395 | 1 / 3 / 8 / 9 | 11 / 27 / 32 / 35 |
| Fact negative | 594 | 1 / 6 / 9 / 9 | 3 / 28 / 32 / 42 |

**Design feasibility.** Counts support 30 development + 100 held-out refine questions and 50 distinct fact questions, subject to semantic checks and overlap exclusions. Controlled clean/noisy/missing-support sets can be built from supplied refine pools, but upstream negatives may still support an answer and a positive may not independently cover every required claim. Unmanipulated BM25 is feasible over supplied passages; per-question pools and a pooled corpus are different protocols, and neither recreates open-web retrieval. Define the corpus, deduplication, top-k and tie-breaking before splitting. Fact mixed/false-only conditions need pair and support audits, including text-overlap checks; some rows have just one aligned pair, so an upstream-style mixed set with distinct source indices cannot use those rows. This audit did not select splits, set thresholds, or run models on RGB.

## Model smoke tests

Both snapshots were obtained with Hugging Face Hub `model_info` and `snapshot_download(repo_id, revision=sha, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])`, using `HF_HOME="$PWD/.cache/huggingface"` and `HF_HUB_DISABLE_XET=1`. Only the models' public artifacts were downloaded; inference took place locally using pinned snapshot paths. The subsequent smoke commands used `HF_HUB_OFFLINE=1`. No fallback was downloaded or selected.

| Model | Revision |
|---|---|
| [Qwen3 4-bit MLX](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) | `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b` |
| [DeBERTa NLI](https://huggingface.co/cross-encoder/nli-deberta-v3-small) | `fa2804872c3b4bd748f38c0185cc85775361e735` |

```sh
export HF_HUB_OFFLINE=1
hub=.cache/huggingface/hub
.venv-phase1/bin/python experiments/phase_01_smoke.py verifier "$hub/models--cross-encoder--nli-deberta-v3-small/snapshots/fa2804872c3b4bd748f38c0185cc85775361e735"
.venv-phase1/bin/python experiments/phase_01_smoke.py generator "$hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"
```

### NLI: verified mapping and synthetic examples

CPU, four PyTorch threads; evidence supplied before the claim. The actual configured mapping was **0 contradiction, 1 entailment, 2 neutral**. All three top labels matched expectations.

| Premise → claim | Contradiction | Entailment | Neutral | Wall latency |
|---|---:|---:|---:|---:|
| Pharmacy closes at 6 p.m. on Mondays → same claim | 0.000600 | 0.995691 | 0.003710 | 306.5 ms |
| Pharmacy closes at 6 p.m. on Mondays → sells reading glasses | 0.003637 | 0.000290 | 0.996073 | 21.2 ms |
| Pharmacy closed every Sunday → open on Sundays | 0.997211 | 0.001964 | 0.000825 | 20.6 ms |

Cached tokenizer/model loading: 8.713 s, excluding Python imports. Peak process RSS: 739,786,752 bytes (0.689 GiB). First forward includes startup overhead. The three pairs test wiring, not calibration, accuracy on RGB, or verifier overhead at experiment-scale batch sizes. The synthetic entailment case is deliberately trivial.

### Qwen3: local generation

**Measured:** cached model/tokenizer load **1.187 s** (Python imports and downloads excluded). Native MLX GPU, checkpoint config 4-bit/group size 64, one process, greedy decoding, 64 generated-token cap, no explicit warm-up, no reuse of prior prompts. Wall latency includes chat formatting, tokenisation, prefill, decoding and synchronisation.

| Synthetic question | Input tokens | Reported generated tokens | Wall time | MLX decode tok/s | Outcome |
|---|---:|---:|---:|---:|---|
| Capital of Ireland | 20 | 8 | 2.216 s | 34.95 | Dublin; natural stop |
| Why the sky appears blue | 20 | 42 | 1.568 s | 29.99 | Rayleigh-scattering explanation; natural stop |
| Three ways to conserve water | 18 | 64 | 2.290 s | 30.15 | Hit cap before completing the list |

Latency mean **2.025 s**, median **2.216 s**, nearest-rank p95 **2.290 s** (the maximum in this three-item smoke test, not a population estimate). MLX throughput and token counts are reported by the stream API; they are not wall-clock throughput. The first call had visibly slower prefill (11 vs. 124–139 tok/s for the next two); this run does not isolate first-call overhead or control filesystem cache state. Peak MLX allocator memory was **2,408,430,902 bytes (2.24 GiB)** and process peak RSS was **1,618,345,984 bytes (1.51 GiB)**. The two counters cover different allocations and are not additive or system-wide. Qwen snapshot cache occupies about **2.1 GiB**. Final available disk was 152 GiB.

## Decision and next steps

The agreed generator and verifier both run locally; no fallback or methodology change is needed for Phase 1. These short single-model tests establish feasibility, not the combined memory, long-context latency, or computational overhead of the eventual RAG system. Passage lengths above are words; actual token budgets and verifier truncation rates remain unmeasured.

After approval, define the natural BM25 corpus and evidence construction rules, audit duplicates and evidence quality, specify multi-answer scoring and the independent support rubric, and freeze disjoint splits. Benchmark representative context lengths and verifier batches on development-only or synthetic inputs before fixing a generation cap or estimating full runtime. Do not select thresholds on either held-out set. No splits, threshold tuning, RAG pipeline, full runs, commits or pushes were performed.
