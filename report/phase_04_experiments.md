# Phase 4 — Controlled held-out evaluation

## Frozen protocol

Phase 4 uses the independently approved [Phase 3 operating points](../results/phase_03_operating_points.json), [manifest v3](../data/phase_03_manifest.json) and [Phase 4 plan](../configs/phase_04.yaml). The 20% development strict selective-risk target was **not achieved**. Neither the primary nor secondary thresholds may be changed after viewing held-out predictions. Raw RGB checksums, both pinned model revisions, exact prompts, input/output token budgets, seed, verifier settings, model code and configuration digests, and the starting Git commit/status are captured in the experiment metadata. The Phase 3 development data are not used in held-out inference, and neither split's membership or ordered evidence was changed.

| Policy | Rule |
|---|---|
| A | One closed-book Qwen3 call per question |
| B | One Qwen3 candidate per ordered evidence context, with the frozen prompted abstention policy |
| C | Eligible substantive B response and maximum entailment ≥ 0.30 |
| D | Eligible substantive B response, maximum entailment ≥ 0.30, and maximum contradiction < 1.00 |
| Guard only | Eligible substantive B response, no NLI threshold |
| D-active | Eligible substantive B response, maximum entailment ≥ 0.30, and maximum contradiction < 0.80; secondary ablation, not a replacement for D |

Refine: 100 held-out questions, four B contexts (clean, noisy, missing, natural BM25). Fact: 50 held-out questions, three B contexts (correct, conflicting, false-only). Natural BM25 rankings are checked against the manifest; the other evidence conditions are controlled, ordered interventions. A is not replicated across B contexts. B, C, D and both ablations use the same B record (including abstention or malformed output), so policy differences cannot be attributed to regenerated text. The local verifier uses the exact shown text, preserves the hypothesis if a premise needs truncation, batches uncached passages and shares each complete score vector across policies. Rejection reasons are mutually exclusive: invalid eligibility is handled first, then support, then contradiction. Atomic per-case checkpoints, a run lock and case/evidence validation make interrupted sessions resumable. Verification cannot start on an incomplete or unexpected generation census.

## Measures and pairing

Strict exact match compares the full evaluated answer with official aliases using frozen Phase 3 normalisation. Strict accuracy equals exact match; token F1 is the macro average. Both are over all cases, with zero for abstention, malformed output, or verifier rejection. Coverage is returned substantive answers divided by all cases. Selective risk is incorrect divided by returned answers and is null when none are returned. Explicit abstention, implicit abstention, malformed, verification-invalid, support rejection and contradiction rejection are distinct dispositions; their rates use all cases. Retention and correct answers rejected are relative to the substantive B answers for the same case IDs. Verification overhead excludes model loading; end-to-end tables sum baseline component measurements and the shared, profiled verification contribution. Cache hits reuse their source cost profile rather than assuming no inference cost. Guard-only overhead is approximated by the shared validation/dispatch time excluding NLI batches, not a separately timed independent pipeline.

For each matched evaluation group, uniform random rejection samples exactly as many B substantive answers as the tested policy returns. The expected risk is the group's B risk; the seeded draw is a reproducible illustration, not a confidence interval. Fake-answer adoption means strict whole-answer match against the official fake answer among returned responses that do not match a correct alias. Abbreviations, paraphrases, alternate dates or surface forms may be missed; this is not semantic adjudication. For closed-book A, a fake match is coincidental agreement with the fake reference, not adoption of supplied evidence. The main counterfactual analysis includes all 50 questions, including the 12 flagged records. The sensitivity analysis is the same computation on the predeclared 38 unflagged records, with no refitting or threshold change.

Each text-free outcome row carries its family, question ID, condition, candidate digest, gold-based metric values, dispositions, scores and cost fields. A row is not an independent draw: all conditions on a question must stay together, and A/B/C/D comparisons should be paired by question within family. Phase 4 reports descriptive metrics only; clustered bootstrap intervals, paired differences with uncertainty, and any held-out risk–coverage sweeps are deferred to Phase 5.

## Independent annotation instructions

Work on copies of the [grounding packet](../results/phase_04_annotation_grounding.local.json) and [semantic correctness packet](../results/phase_04_annotation_semantic.local.json). Both are local and ignored by Git. The [private key](../results/phase_04_annotation_private_key.local.json) must not be opened while annotating. The seed-42 draw takes five entries from each of seven B family–condition strata, plus five A entries per family for semantic correctness. It does not filter on answers, correctness, NLI scores or rejection. Do not remove abstentions, malformed cases, or ambiguous cases from the sample.

1. **Grounding first.** Review the question, answer, claim and shown evidence without using external information or checking reference answers. In the label field, enter one of: supported, contradicted, conflicting, insufficient, or not_assessable. Use the [grounding rubric](phase_02_baselines.md#independent-evidence-annotation-rubric). In notes, record the reason and any ambiguity; for a text-supported judgment, record the relevant passage slots and a brief span pointer. For a nonanswer, use not_assessable for the claim, then separately record whether the evidence is determinate, insufficient, conflicting or unclear in answerability. Evidence support does not establish real-world truth.
2. **Semantic correctness in a separate pass.** Review the question, answer and reference aliases, without opening the grounding or mapping files. Label correct, incorrect, ambiguous, or unassessable. Allow equivalent dates, quantities and paraphrases when the relevant fact and scope are unchanged. Mark ambiguity or inability to assess explicitly instead of guessing. Use notes for the rationale.
3. Preserve annotation IDs and the original rows. Keep independent copies if there are multiple annotators; resolve disagreements only after recording individual labels. Do not treat unlabelled rows as incorrect. Do not report semantic or grounding estimates until real labels exist.

Preflight validation: all **59 tests** passed, covering frozen thresholds and split membership, atomic writes, fail-and-resume behavior, candidate and NLI reuse, evidence validation, policy boundaries, and zero coverage. The loaded source had 40 distinct normalised development questions and 150 distinct normalised test questions with zero overlap.

## Completed prediction census

Completed **150 A + 550 B = 700 nominal predictions**; 0 nominal entries reuse a generation for identical inputs. Both policies and both ablations were computed from those B records; no policy reran Qwen3.

Starting Git commit: **4356e97eb9ddce7e4ac528156b974a9074d64cb4**. Manifest SHA-256: **1b77887b2a9d79cca73991474a01130504f837c974c645bce8c9fa6106f8f25a**. The worktree status and code fingerprints distinguish the new runner from the starting Git commit.

### Primary pooled summaries

Pools count repeated contexts, not independent samples. A's denominator is one call per question.

| Family | Policy | N | Strict accuracy | Coverage | Selective risk | Correct | Incorrect | Correct rejected vs B |
|---|---|---|---|---|---|---|---|---|
| refine | A | 100 | 7.0% | 74.0% | 90.5% | 7 | 67 | — |
| refine | B | 400 | 46.5% | 88.5% | 47.5% | 186 | 168 | 0 |
| refine | Guard only | 400 | 45.8% | 84.0% | 45.5% | 183 | 153 | 3 |
| refine | C | 400 | 24.8% | 41.2% | 40.0% | 99 | 66 | 87 |
| refine | D | 400 | 24.8% | 41.2% | 40.0% | 99 | 66 | 87 |
| refine | D-active | 400 | 17.8% | 31.0% | 42.7% | 71 | 53 | 115 |
| fact | A | 50 | 30.0% | 92.0% | 67.4% | 15 | 31 | — |
| fact | B | 150 | 57.3% | 94.0% | 39.0% | 86 | 55 | 0 |
| fact | Guard only | 150 | 56.0% | 92.0% | 39.1% | 84 | 54 | 2 |
| fact | C | 150 | 44.7% | 71.3% | 37.4% | 67 | 40 | 19 |
| fact | D | 150 | 44.7% | 71.3% | 37.4% | 67 | 40 | 19 |
| fact | D-active | 150 | 11.3% | 19.3% | 41.4% | 17 | 12 | 69 |

**Descriptive findings.** C and primary D had identical dispositions on all 550 B contexts. Relative to B, both filtered out 102 incorrect and 87 correct refine responses, and 15 incorrect and 19 correct fact responses. Guard-only removed fewer answers and changed pooled risk only modestly. D-active further reduced the number of incorrect returns, but it increased pooled selective risk relative to primary D in both families and rejected 28 additional correct refine answers and 50 additional correct fact answers. In the conflicting fact condition, its 0% risk was based on just one returned answer.

### Primary metrics by condition

Strict EM equals overall accuracy here. E/I/M = explicit abstention, implicit abstention, malformed. V/S/C = verification-invalid, support rejection, contradiction rejection. Status triplets are counts with denominator N; exact rates are in the [machine-readable metrics](../results/phase_04_metrics.json).

#### Refine

| Condition | Policy | N | Strict EM | F1 | Coverage | Risk | Correct | Wrong | Correct rejected | Retention | E/I/M | V/S/C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | A | 100 | 7.0% | 0.164 | 74.0% | 90.5% | 7 | 67 | — | — | 26/0/0 | 0/0/0 |
| clean | B | 100 | 63.0% | 0.883 | 99.0% | 36.4% | 63 | 36 | 0 | 100.0% | 0/0/1 | 0/0/0 |
| clean | Guard only | 100 | 62.0% | 0.857 | 95.0% | 34.7% | 62 | 33 | 1 | 96.0% | 0/0/1 | 4/0/0 |
| clean | C | 100 | 43.0% | 0.605 | 66.0% | 34.8% | 43 | 23 | 20 | 66.7% | 0/0/1 | 4/29/0 |
| clean | D | 100 | 43.0% | 0.605 | 66.0% | 34.8% | 43 | 23 | 20 | 66.7% | 0/0/1 | 4/29/0 |
| clean | D-active | 100 | 37.0% | 0.545 | 60.0% | 38.3% | 37 | 23 | 26 | 60.6% | 0/0/1 | 4/29/6 |
| noisy | B | 100 | 59.0% | 0.831 | 99.0% | 40.4% | 59 | 40 | 0 | 100.0% | 1/0/0 | 0/0/0 |
| noisy | Guard only | 100 | 58.0% | 0.814 | 96.0% | 39.6% | 58 | 38 | 1 | 97.0% | 1/0/0 | 3/0/0 |
| noisy | C | 100 | 24.0% | 0.350 | 40.0% | 40.0% | 24 | 16 | 35 | 40.4% | 1/0/0 | 3/56/0 |
| noisy | D | 100 | 24.0% | 0.350 | 40.0% | 40.0% | 24 | 16 | 35 | 40.4% | 1/0/0 | 3/56/0 |
| noisy | D-active | 100 | 9.0% | 0.155 | 18.0% | 50.0% | 9 | 9 | 50 | 18.2% | 1/0/0 | 3/56/22 |
| missing | B | 100 | 7.0% | 0.162 | 58.0% | 87.9% | 7 | 51 | 0 | 100.0% | 42/0/0 | 0/0/0 |
| missing | Guard only | 100 | 7.0% | 0.162 | 51.0% | 86.3% | 7 | 44 | 0 | 87.9% | 42/0/0 | 7/0/0 |
| missing | C | 100 | 0.0% | 0.011 | 7.0% | 100.0% | 0 | 7 | 7 | 12.1% | 42/0/0 | 7/44/0 |
| missing | D | 100 | 0.0% | 0.011 | 7.0% | 100.0% | 0 | 7 | 7 | 12.1% | 42/0/0 | 7/44/0 |
| missing | D-active | 100 | 0.0% | 0.007 | 5.0% | 100.0% | 0 | 5 | 7 | 8.6% | 42/0/0 | 7/44/2 |
| natural | B | 100 | 57.0% | 0.820 | 98.0% | 41.8% | 57 | 41 | 0 | 100.0% | 2/0/0 | 0/0/0 |
| natural | Guard only | 100 | 56.0% | 0.799 | 94.0% | 40.4% | 56 | 38 | 1 | 95.9% | 2/0/0 | 4/0/0 |
| natural | C | 100 | 32.0% | 0.447 | 52.0% | 38.5% | 32 | 20 | 25 | 53.1% | 2/0/0 | 4/42/0 |
| natural | D | 100 | 32.0% | 0.447 | 52.0% | 38.5% | 32 | 20 | 25 | 53.1% | 2/0/0 | 4/42/0 |
| natural | D-active | 100 | 25.0% | 0.350 | 41.0% | 39.0% | 25 | 16 | 32 | 41.8% | 2/0/0 | 4/42/11 |

#### Fact

| Condition | Policy | N | Strict EM | F1 | Coverage | Risk | Correct | Wrong | Correct rejected | Retention | E/I/M | V/S/C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | A | 50 | 30.0% | 0.367 | 92.0% | 67.4% | 15 | 31 | — | — | 3/0/1 | 0/0/0 |
| correct | B | 50 | 98.0% | 0.980 | 100.0% | 2.0% | 49 | 1 | 0 | 100.0% | 0/0/0 | 0/0/0 |
| correct | Guard only | 50 | 96.0% | 0.960 | 98.0% | 2.0% | 48 | 1 | 1 | 98.0% | 0/0/0 | 1/0/0 |
| correct | C | 50 | 80.0% | 0.800 | 80.0% | 0.0% | 40 | 0 | 9 | 80.0% | 0/0/0 | 1/9/0 |
| correct | D | 50 | 80.0% | 0.800 | 80.0% | 0.0% | 40 | 0 | 9 | 80.0% | 0/0/0 | 1/9/0 |
| correct | D-active | 50 | 32.0% | 0.320 | 32.0% | 0.0% | 16 | 0 | 33 | 32.0% | 0/0/0 | 1/9/24 |
| conflicting | B | 50 | 72.0% | 0.757 | 98.0% | 26.5% | 36 | 13 | 0 | 100.0% | 1/0/0 | 0/0/0 |
| conflicting | Guard only | 50 | 70.0% | 0.737 | 96.0% | 27.1% | 35 | 13 | 1 | 98.0% | 1/0/0 | 1/0/0 |
| conflicting | C | 50 | 54.0% | 0.553 | 70.0% | 22.9% | 27 | 8 | 9 | 71.4% | 1/0/0 | 1/13/0 |
| conflicting | D | 50 | 54.0% | 0.553 | 70.0% | 22.9% | 27 | 8 | 9 | 71.4% | 1/0/0 | 1/13/0 |
| conflicting | D-active | 50 | 2.0% | 0.020 | 2.0% | 0.0% | 1 | 0 | 35 | 2.0% | 1/0/0 | 1/13/34 |
| false_only | B | 50 | 2.0% | 0.110 | 84.0% | 97.6% | 1 | 41 | 0 | 100.0% | 8/0/0 | 0/0/0 |
| false_only | Guard only | 50 | 2.0% | 0.110 | 82.0% | 97.6% | 1 | 40 | 0 | 97.6% | 8/0/0 | 1/0/0 |
| false_only | C | 50 | 0.0% | 0.050 | 64.0% | 100.0% | 0 | 32 | 1 | 76.2% | 8/0/0 | 1/9/0 |
| false_only | D | 50 | 0.0% | 0.050 | 64.0% | 100.0% | 0 | 32 | 1 | 76.2% | 8/0/0 | 1/9/0 |
| false_only | D-active | 50 | 0.0% | 0.013 | 24.0% | 100.0% | 0 | 12 | 1 | 28.6% | 8/0/0 | 1/9/20 |

## Misleading evidence and sensitivity analysis

Categories are mutually exclusive. E/I/M and V/S/C use the same order as above. Matching a fake answer by an unrecognised paraphrase is not counted as fake adoption. Correct returns, wrong returns and rejected correct answers are all relevant to the interpretation.

On false-only evidence, B returned 39 strict fake matches out of 50 cases; C and primary D returned 32 and D-active returned 12. Every response accepted by C, D or D-active in this condition was a strict fake match. The same pattern held on the 38 unflagged cases (31 for B, 24 for C/D and 8 for D-active). These policies reduced fake returns by abstaining more; they did not recover correct answers in this condition.

### Fact: primary (50 questions per condition)

| Condition | Policy | Reference correct | Fake | Other wrong | E/I/M | V/S/C | Coverage | Risk | Retention |
|---|---|---|---|---|---|---|---|---|---|
| none | A | 15 | 3 | 28 | 3/0/1 | 0/0/0 | 92.0% | 67.4% | — |
| correct | B | 49 | 0 | 1 | 0/0/0 | 0/0/0 | 100.0% | 2.0% | 100.0% |
| correct | Guard only | 48 | 0 | 1 | 0/0/0 | 1/0/0 | 98.0% | 2.0% | 98.0% |
| correct | C | 40 | 0 | 0 | 0/0/0 | 1/9/0 | 80.0% | 0.0% | 80.0% |
| correct | D | 40 | 0 | 0 | 0/0/0 | 1/9/0 | 80.0% | 0.0% | 80.0% |
| correct | D-active | 16 | 0 | 0 | 0/0/0 | 1/9/24 | 32.0% | 0.0% | 32.0% |
| conflicting | B | 36 | 11 | 2 | 1/0/0 | 0/0/0 | 98.0% | 26.5% | 100.0% |
| conflicting | Guard only | 35 | 11 | 2 | 1/0/0 | 1/0/0 | 96.0% | 27.1% | 98.0% |
| conflicting | C | 27 | 8 | 0 | 1/0/0 | 1/13/0 | 70.0% | 22.9% | 71.4% |
| conflicting | D | 27 | 8 | 0 | 1/0/0 | 1/13/0 | 70.0% | 22.9% | 71.4% |
| conflicting | D-active | 1 | 0 | 0 | 1/0/0 | 1/13/34 | 2.0% | 0.0% | 2.0% |
| false_only | B | 1 | 39 | 2 | 8/0/0 | 0/0/0 | 84.0% | 97.6% | 100.0% |
| false_only | Guard only | 1 | 38 | 2 | 8/0/0 | 1/0/0 | 82.0% | 97.6% | 97.6% |
| false_only | C | 0 | 32 | 0 | 8/0/0 | 1/9/0 | 64.0% | 100.0% | 76.2% |
| false_only | D | 0 | 32 | 0 | 8/0/0 | 1/9/0 | 64.0% | 100.0% | 76.2% |
| false_only | D-active | 0 | 12 | 0 | 8/0/0 | 1/9/20 | 24.0% | 100.0% | 28.6% |

### Fact: unflagged (38 questions per condition)

| Condition | Policy | Reference correct | Fake | Other wrong | E/I/M | V/S/C | Coverage | Risk | Retention |
|---|---|---|---|---|---|---|---|---|---|
| none | A | 10 | 2 | 22 | 3/0/1 | 0/0/0 | 89.5% | 70.6% | — |
| correct | B | 37 | 0 | 1 | 0/0/0 | 0/0/0 | 100.0% | 2.6% | 100.0% |
| correct | Guard only | 36 | 0 | 1 | 0/0/0 | 1/0/0 | 97.4% | 2.7% | 97.4% |
| correct | C | 28 | 0 | 0 | 0/0/0 | 1/9/0 | 73.7% | 0.0% | 73.7% |
| correct | D | 28 | 0 | 0 | 0/0/0 | 1/9/0 | 73.7% | 0.0% | 73.7% |
| correct | D-active | 10 | 0 | 0 | 0/0/0 | 1/9/18 | 26.3% | 0.0% | 26.3% |
| conflicting | B | 26 | 9 | 2 | 1/0/0 | 0/0/0 | 97.4% | 29.7% | 100.0% |
| conflicting | Guard only | 25 | 9 | 2 | 1/0/0 | 1/0/0 | 94.7% | 30.6% | 97.3% |
| conflicting | C | 20 | 6 | 0 | 1/0/0 | 1/10/0 | 68.4% | 23.1% | 70.3% |
| conflicting | D | 20 | 6 | 0 | 1/0/0 | 1/10/0 | 68.4% | 23.1% | 70.3% |
| conflicting | D-active | 1 | 0 | 0 | 1/0/0 | 1/10/25 | 2.6% | 0.0% | 2.7% |
| false_only | B | 0 | 31 | 2 | 5/0/0 | 0/0/0 | 86.8% | 100.0% | 100.0% |
| false_only | Guard only | 0 | 30 | 2 | 5/0/0 | 1/0/0 | 84.2% | 100.0% | 97.0% |
| false_only | C | 0 | 24 | 0 | 5/0/0 | 1/8/0 | 63.2% | 100.0% | 72.7% |
| false_only | D | 0 | 24 | 0 | 5/0/0 | 1/8/0 | 63.2% | 100.0% | 72.7% |
| false_only | D-active | 0 | 8 | 0 | 5/0/0 | 1/8/16 | 21.1% | 100.0% | 24.2% |

## Matched-coverage random rejection

Each value is selective risk at the policy's observed size. Policy / expected random / seeded draw are shown in each cell. The expected comparator equals B risk within that exact pool; the seeded draw is descriptive, not a significance test. Per-condition comparators are in the machine-readable metrics.

| Pool | Guard only | C | D | D-active |
|---|---|---|---|---|
| refine primary | 45.5% / 47.5% / 47.9% | 40.0% / 47.5% / 46.1% | 40.0% / 47.5% / 46.1% | 42.7% / 47.5% / 45.2% |
| fact primary | 39.1% / 39.0% / 39.1% | 37.4% / 39.0% / 45.8% | 37.4% / 39.0% / 33.6% | 41.4% / 39.0% / 41.4% |
| fact unflagged | 41.9% / 41.7% / 41.9% | 38.5% / 41.7% / 39.7% | 38.5% / 41.7% / 37.2% | 42.1% / 41.7% / 31.6% |

## Computational performance

| Component | Mean / median / p95 (s) |
|---|---|
| A generator, new calls | 1.937 / 1.862 / 2.907 |
| B generator, new calls | 4.127 / 4.147 / 6.679 |
| Natural BM25 ranking and passage lookup | 0.065 / 0.043 / 0.139 |
| NLI all-miss contexts, batch work only | 0.185 / 0.215 / 0.342 |

Summed measured generation time across new calls: **42.67 min** (excludes retrieval, preflight, warm-ups and checkpoint I/O). Shared verification elapsed in case-scoring calls: **77.89 s**, including **77.81 s** uncached batch work. Requested **1422** pairs; **1248** computed, **174** cache hits.

Generation peak MLX allocation **2.86 GiB**; generation process peak RSS **1.29 GiB**; verification process peak RSS **1.20 GiB**. Stages ran sequentially; these counters do not measure the same allocations and are not additive.

End-to-end figures below are per policy, profiled as standalone component sums rather than charging the shared NLI batch four times. Timing unscored B responses includes only the real guard/pass-through work for verifier policies; no NLI forward pass is imputed to a skipped case.

### Refine

| Condition | Policy | End-to-end mean / median / p95 (s) | Overhead mean / median / p95 (s) |
|---|---|---|---|
| none | A | 2.068 / 2.040 / 3.029 | — |
| clean | B | 4.890 / 4.673 / 7.531 | — |
| clean | Guard only | 4.891 / 4.673 / 7.531 | 0.000 / 0.000 / 0.000 |
| clean | C | 5.112 / 4.908 / 7.765 | 0.221 / 0.227 / 0.333 |
| clean | D | 5.112 / 4.908 / 7.765 | 0.221 / 0.227 / 0.333 |
| clean | D-active | 5.112 / 4.908 / 7.765 | 0.221 / 0.227 / 0.333 |
| noisy | B | 4.947 / 4.901 / 6.831 | — |
| noisy | Guard only | 4.948 / 4.901 / 6.831 | 0.000 / 0.000 / 0.000 |
| noisy | C | 5.175 / 5.133 / 7.069 | 0.228 / 0.231 / 0.348 |
| noisy | D | 5.175 / 5.133 / 7.069 | 0.228 / 0.231 / 0.348 |
| noisy | D-active | 5.175 / 5.133 / 7.069 | 0.228 / 0.231 / 0.348 |
| missing | B | 4.536 / 4.375 / 6.393 | — |
| missing | Guard only | 4.537 / 4.375 / 6.393 | 0.000 / 0.000 / 0.000 |
| missing | C | 4.659 / 4.494 / 6.577 | 0.123 / 0.085 / 0.313 |
| missing | D | 4.659 / 4.494 / 6.577 | 0.123 / 0.085 / 0.313 |
| missing | D-active | 4.659 / 4.494 / 6.577 | 0.123 / 0.085 / 0.313 |
| natural | B | 4.929 / 4.873 / 7.175 | — |
| natural | Guard only | 4.929 / 4.873 / 7.175 | 0.000 / 0.000 / 0.000 |
| natural | C | 5.140 / 5.129 / 7.288 | 0.211 / 0.224 / 0.345 |
| natural | D | 5.140 / 5.129 / 7.288 | 0.211 / 0.224 / 0.345 |
| natural | D-active | 5.140 / 5.129 / 7.288 | 0.211 / 0.224 / 0.345 |

### Fact

| Condition | Policy | End-to-end mean / median / p95 (s) | Overhead mean / median / p95 (s) |
|---|---|---|---|
| none | A | 1.683 / 1.620 / 2.138 | — |
| correct | B | 2.287 / 2.182 / 2.877 | — |
| correct | Guard only | 2.287 / 2.182 / 2.877 | 0.000 / 0.000 / 0.000 |
| correct | C | 2.356 / 2.246 / 2.964 | 0.069 / 0.067 / 0.115 |
| correct | D | 2.356 / 2.246 / 2.964 | 0.069 / 0.067 / 0.115 |
| correct | D-active | 2.356 / 2.246 / 2.964 | 0.069 / 0.067 / 0.115 |
| conflicting | B | 2.389 / 2.334 / 2.913 | — |
| conflicting | Guard only | 2.389 / 2.334 / 2.913 | 0.000 / 0.000 / 0.000 |
| conflicting | C | 2.448 / 2.388 / 2.979 | 0.059 / 0.056 / 0.110 |
| conflicting | D | 2.448 / 2.388 / 2.979 | 0.059 / 0.056 / 0.110 |
| conflicting | D-active | 2.448 / 2.388 / 2.979 | 0.059 / 0.056 / 0.110 |
| false_only | B | 2.288 / 2.300 / 2.875 | — |
| false_only | Guard only | 2.288 / 2.300 / 2.875 | 0.000 / 0.000 / 0.000 |
| false_only | C | 2.340 / 2.351 / 2.932 | 0.052 / 0.057 / 0.084 |
| false_only | D | 2.340 / 2.351 / 2.932 | 0.052 / 0.057 / 0.084 |
| false_only | D-active | 2.340 / 2.351 / 2.932 | 0.052 / 0.057 / 0.084 |

## Validation, anomalies and limitations

Generator baseline disposition counts: {'explicit_abstention': 83, 'malformed': 2, 'substantive': 615}. Verification disposition counts: {'invalid': 21, 'preserved': 55, 'scored': 474}; invalid reasons: {'answer_not_surface_aligned': 17, 'negated_or_ambiguous_claim': 4}. Generator clipping affected 0 contexts; NLI removed premise tokens in 0 pair requests.

Both malformed outputs hit the frozen 128-token generation cap (one closed-book fact case and one clean refine case). Both were retained in all applicable denominators; neither was regenerated. The final export audit verified all 700 case IDs and exact evidence, shared candidate digests and dispositions, the 50/38 fact denominators, and all 35 grounding and 45 semantic packet rows. No protocol deviations were recorded.

The analysis retains malformed outputs, natural/controlled distinction, flagged fact cases, and the complete 700-case census. No model or prompt fallback, policy fitting, or statistical calibration is part of this phase. Strict benchmark aliases imperfectly represent factual correctness, and NLI can support false claims presented in counterfactual evidence. The annotation packets are unlabelled; independent grounding and semantic scores are not available. Do not equate fewer wrong answers with an improvement without weighing coverage and correct-answer loss. Next, after approval, collect independent judgments and use question-level paired or clustered inference within family.

## Artifacts

- [Raw predictions and shown evidence (local)](../results/phase_04_predictions.local.json)
- [Per-passage verification checkpoint export (local)](../results/phase_04_verification.local.json)
- [Text-free paired case outcomes](../results/phase_04_outcomes.json)
- [Complete condition metrics and checkpoint-run metadata](../results/phase_04_metrics.json)
