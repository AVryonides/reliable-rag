# Evidence Verification and Selective Abstention for Reliable Retrieval-Augmented Language Models

**Alexandros Vryonides · Independent research project**
[Research report (PDF)](report/research_report.pdf) · [LaTeX source](report/research_report.tex) · [Statistical results](results/phase_05_statistics.json) · [Annotation aggregates](results/phase_06_annotation_aggregates.json)

This is an independent technical report, not a peer-reviewed publication or an official Trinity College Dublin paper.

## Research question

Can a lightweight verifier help a retrieval-augmented language model decide **when not to answer**? The study separates three questions: whether retrieval improves strict accuracy, whether NLI selects better answers than condition-matched rejection, and whether evidence agreement protects against misleading evidence.

## Design

```text
Question ────────────────────► Qwen3 ──► closed-book answer (A)
Question + ordered evidence ─► Qwen3 ──► shared RAG answer and claim (B)
                                              │
                                     consistency guard
                                              │
                               cached passage-by-claim NLI
                                              │
                                   C / primary D / D-active
```

All filtered policies reuse the exact same B candidate and visible evidence. On **150 held-out questions**, there were **700 predictions**: 150 closed-book and 550 evidence-conditioned. Refine evaluated clean, noisy, missing, and natural BM25 conditions; fact evaluated correct, conflicting, and false-only evidence. Thresholds were selected on a separate 40-question development set and frozen before test inference. Neither primary verifier met the 20% development selective-risk target. Test uncertainty uses 10,000 paired, family-stratified question-cluster resamples.

## Results

Pooled estimates below describe 550 repeated held-out contexts, not 550 independent questions.

| Policy | Strict accuracy | Coverage | Selective risk among returns |
|---|---:|---:|---:|
| Conventional RAG B | 49.45% | 90.00% | 45.05% |
| Consistency guard only | 48.55% | 86.18% | 43.67% |
| Primary verified C and D | 30.18% | 49.45% | 38.97% |
| Secondary D-active | 16.00% | 27.82% | 42.48% |

- C minus B pooled risk was **−6.08 percentage points** (95% paired CI −10.64 to −1.56), but C returned 106 fewer correct answers.
- Compared with **condition-matched random acceptance from the guard-passing pool**, C's risk difference was **−0.49 points** (95% CI −4.61 to +3.49): an incremental benefit was not established.
- Primary C and D made identical decisions. D-active returned fewer wrong answers but had higher observed pooled risk and lower coverage than primary D.
- Every primary verified answer returned with false-only evidence matched the fake answer (**32/32**). Evidence agreement did not establish factual truth.

The small annotation sample returned 31, 20 and 11 of the same 35 B contexts for B, C/D and D-active. Grounding-supported fractions were **21/31, 16/20, and 9/11**; assessable semantic-correct fractions were **22/31, 15/20, and 9/11**. Higher conditional proportions came with fewer supported and correct answers delivered. Three distinct B answers were semantically correct despite missing the strict benchmark aliases. These are descriptive annotation counts, not full-dataset performance.

**Figures:** [risk–coverage](figures/phase_05_risk_coverage.pdf) · [paired intervals](figures/phase_05_paired_differences.pdf) · [return distributions](figures/phase_05_answer_distribution.pdf) · [counterfactual outcomes](figures/phase_05_counterfactual_rates.pdf) · [latency](figures/phase_05_latency.pdf)

## Reproduce the analysis

With Python 3.11 in an isolated environment on Apple Silicon:

```sh
python3.11 -m venv .venv-phase1
.venv-phase1/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv-phase1/bin/python -m pytest -q
.venv-phase1/bin/python -m experiments.phase_05_analysis
.venv-phase1/bin/python -m experiments.phase_05_figures
```

These analysis commands do not run inference. The public-ready annotation aggregate can be inspected without raw labels; reproducing that export with `experiments.phase_06_annotations` requires the completed private local files. For data/model setup and the checkpointed inference protocol, see [Phase 1 setup](report/phase_01_setup.md) and [Phase 4 experiments](report/phase_04_experiments.md). See the [Phase 5 methods](report/phase_05_analysis.md) for definitions, failure analysis and the annotation workflow. To compile the paper with TeX Live, run `latexmk -pdf research_report.tex` from the [report directory](report/).

## Attribution, limitations and disclosure

- **Dataset:** Chen et al.'s [RGB benchmark](https://doi.org/10.1609/aaai.v38i16.29728), official [data repository](https://github.com/chen700564/RGB); see the pinned commit, checksums and **CC BY-NC-SA 4.0** terms in [dataset provenance](report/phase_01_setup.md#rgb-provenance).
- **Models:** [MLX Community Qwen3-4B-Instruct-2507 4-bit](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) and [Sentence Transformers DeBERTa NLI cross-encoder](https://huggingface.co/cross-encoder/nli-deberta-v3-small). Exact revisions are recorded in the [generation configuration](configs/phase_02.yaml) and [verifier configuration](configs/phase_03.yaml).
- **Limits:** one generator and verifier, curated English evidence, synthetic substitutions, alias-sensitive exact match and a small stratified annotation sample. No general reliability or independent human-validation claim is made. Raw datasets, weights, source-containing predictions and individual annotations remain local and untracked.
- **AI disclosure:** AI tools assisted software development, analysis tooling and report drafting. The author confirmed AI assistance with annotation judgments; the tool, scope and responsibility for final labels are pending confirmation. The annotations should not be read as AI-independent judgments.
