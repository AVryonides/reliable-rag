# Evidence Verification and Selective Abstention for Reliable RAG

An independent empirical study of whether lightweight evidence verification and selective abstention improve factual reliability when retrieval is incomplete, noisy, or misleading. Inference runs locally on Apple Silicon.

## Research questions

- How do factual accuracy, coverage, and selective risk change when retrieval is noisy, missing support, unmanipulated, or counterfactual?
- Can an independent entailment gate reduce unsupported responses, and does an additional contradiction gate help when supplied sources conflict?
- What latency and coverage costs accompany any reliability gains?

The comparison is A (Qwen3 without retrieval), B (the same model with supplied evidence and prompted abstention), and, in a later phase, C/D (post-generation verification of the **same** B outputs). Phase 2 implements A and B only. The development pilot is exploratory and demonstrates no accuracy or reliability gain.

## Reproduce Phase 2

1. On Apple Silicon, create a Python 3.11 virtual environment and install the pinned packages in [requirements.txt](requirements.txt). The commands below use the original environment name.
2. Follow [Phase 1 setup](report/phase_01_setup.md) to fetch the pinned RGB English JSON Lines files into `data/raw/` and cache the pinned Qwen3 snapshot under `.cache/huggingface/`. The preparation script verifies the raw file checksums. RGB is CC BY-NC-SA 4.0; raw documents and model weights are not redistributed here.
3. From the repository root:

```sh
/opt/homebrew/bin/python3.11 -m venv .venv-phase1
.venv-phase1/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv-phase1/bin/python -m experiments.phase_02_prepare
.venv-phase1/bin/python -m pytest -q
.venv-phase1/bin/python -m experiments.phase_02_pilot
```

The last command runs offline on the first six frozen refine development IDs only. It writes ignored local output that may contain text from the source passages. It does not evaluate either held-out split. Read [Phase 2 baselines](report/phase_02_baselines.md) for pilot measurements, split decisions, and the independent evidence annotation rubric.

## Repository layout

| Location | Role |
|---|---|
| [configs/](configs/) | Seed, pins, retrieval/generation settings and source-index review decisions |
| [data/](data/) | Text-free split and evidence manifest; raw downloads are ignored |
| [src/](src/) | Dataset preparation, BM25, A/B generation and reference-answer metrics |
| [experiments/](experiments/) | Reproducible preparation, smoke tests and development pilot commands |
| [tests/](tests/) | Unit tests for evaluation, parser, retrieval, and evidence construction |
| [results/](results/), [figures/](figures/) | Local run outputs and future figures |
| [report/](report/) | Methods, observations and research limitations |
