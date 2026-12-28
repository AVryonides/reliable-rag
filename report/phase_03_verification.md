# Phase 3 — Evidence verification and development operating points

## Scope and reproduction

This phase uses the pinned RGB, Qwen3 and DeBERTa checkpoints from [Phase 1](phase_01_setup.md) and the approved [Phase 2 baselines](phase_02_baselines.md). [Phase 3 configuration](../configs/phase_03.yaml) specifies the RNG seed, prompt version, NLI budget and threshold objective. Commands and local paths are in the [README](../README.md). No held-out inference, training, remote push or independent human annotation took place.

## Counterfactual review and manifest v3

| Source | Development | Held-out |
|---|---:|---:|
| Refine | 30 (unchanged) | 100 (unchanged) |
| Counterfactual | 10 (new) | 50 (unchanged) |

The [v3 manifest](../data/phase_03_manifest.json) records the source manifest digest, split IDs, ordered passage digests, fact source indices and review flags. It is reproducible with Python 3.11 and seed 42. All 190 question IDs across the four splits are disjoint. Both held-out lists, including order, are unchanged. Of the 21 unused eligible fact records, eleven received flags in the supplementary source-only review and were not eligible for development sampling. The remaining ten passed alignment, distinctness, distractor, and duplicate checks and were sampled in seeded order from the sorted pool. The draw did not use predictions. No existing held-out question was excluded.
The final three flags were added while the inference process was still on refine development. It was stopped before the first counterfactual call; 108 already completed refine outputs were retained after verifying their IDs, contexts and prompts were unchanged. The final fact draw was fixed before any fact inference.

The [source-evidence review log](../configs/phase_03_fact_flags.json) records 23 flagged records (12 in the frozen test set, eleven in the unused pool). This second pass is independent of model outputs, **not an independent human annotation**. In fact ID 061, one aligned pair describes a generically titled CEO introducing Meta; it does not explicitly establish the more specific Facebook CEO relation in the question. The other explicitly establishes the Facebook role. Keep the case in the primary holdout, mark it for sensitivity analysis, and do not infer that the snippets provide equally direct support. Other examples include altered NBA draft dates alongside unchanged weekday text, a host-city substitution alongside unchanged prior host records, and changed winners alongside distinctive nationality or historical clues. The edits may therefore alter more than the intended evidence relation in a reader's interpretation. Flags are diagnostic, not proof that all unflagged records are artefact-free.

A per-question RNG seeded by 42 and the namespaced ID permutes the same three logical passage slots for all counterfactual conditions. Correct uses (true A, true B, distractor), conflicting swaps only B, and false-only swaps A and B. Misleading B occupies slots 1/2/3 respectively **17/16/17 times** in the frozen test set and **2/6/2** in the new development set. Passage identities and within-question matching are unchanged.

## Answer classification and correctness

The original structural parser and raw JSON outputs are preserved. The same second-stage rules apply to A and B; C and D inherit B's decisions for anything non-substantive. Semantic classes are substantive, explicit abstention, implicit abstention, and malformed. Only an exact marker is explicit. For implicit abstention both fields must be complete, recognised nonanswer statements (e.g. unavailable information or inability to determine the answer). Embedded hedges, contrast, mixed content and unrecognised evasions do not suffice. This deliberately sacrifices recall for precision. A candidate with only one nonanswer-like field is not silently discarded; the verification consistency guard marks it invalid.

The [versioned prompts](../src/baseline.py) keep the same grounding/abstention policies while asking for only the requested value or phrase in the answer and one self-contained sentence that restates it without extra facts. Phase03-v2 was used for every development prediction, not the Phase 2 pilot outputs. Generation remained greedy with a 128-token cap and 3,072-token input budget.

Reference aliases and required groups were unchanged. The Phase 2 exact-match and token F1 remain reproducible and are recorded as legacy metrics alongside newer strict metrics. The strict tokenizer preserves currency symbols, signs, decimals, percentages, per-mille signs, comparison operators, fractions and numeric ranges; normalisation does not infer a currency, convert units, guess a date order, or extract an answer from a sentence. English thousands-separator grouping is normalised; ambiguous locale formats need adjudication. Strict metrics use whole-answer alias equality (and token F1), not unrestricted substring evidence. Thus equivalent money phrases, number-plus-unit responses and correct full sentences may be counted as strict misses. The human semantic workflow below evaluates such cases separately and cannot alter the automatic threshold objective.

## Verifier and threshold protocol

Pinned DeBERTa on CPU (four threads), exact configured map: **0 contradiction, 1 entailment, 2 neutral**. For each B substantive candidate whose answer is visibly aligned with its claim, score shown passage as premise and complete claim as hypothesis. Softmax scores are **uncalibrated** model outputs; confident support is not truth. Aggregate S and C independently by maximum across passages. C accepts S ≥ support; D accepts S ≥ support and C < contradiction. Non-substantive B responses are preserved. Answer/claim failures are recorded as verification-invalid, not recovered or attributed to low NLI support. The conservative guard requires the normalised answer sequence to occur in the claim and flags evident negation/contrast or a mixed nonanswer; it neither proves semantic consistency nor resolves paraphrases. C and D share the very same scored B record and cannot generate answers.

The generation path captures the literal document strings returned by clipping and used in prompt construction. Scoring and grounding packets use only those strings. NLI uses premise-only truncation to 512 pair tokens (with special tokens); it checks preservation of the full hypothesis token sequence. A claim that itself leaves no premise room is invalid. The verifier batches uncached passages per candidate, caches the exact premise/hypothesis string pair in the pinned scorer, and shares scores across thresholds and policies.

The support grid (13 cutoffs) and contradiction grid (13 cutoffs) were specified in configuration before scoring. Coverage is accepted/all B contexts, and retention is accepted/B substantive. With at least 50% retention, prefer maximum coverage at empirical strict risk ≤20%, then lower risk. If unattainable, prefer lowest risk subject to retention, then highest coverage. Equal points prefer lower support threshold and then higher contradiction threshold. A zero-answer point has undefined risk, not zero risk. The objective pools four refine and three fact B conditions (150 contexts); the unit is a question–condition, not an independent question. The research operating point gives no population guarantee.

## Independent assessment workflow

Use the local packets exported by verification. Select three examples per available dataset–condition stratum with seed 42, across all response dispositions, not a sample conditioned on rejection. Shuffle and replace condition labels with opaque IDs. Keep the mapping file private from annotators. The grounding packet contains question, answer, claim and exactly the evidence shown; it masks system, condition, reference answers, verifier scores and decisions. Use separate reviewers or rounds for semantic correctness, whose packet contains only question, candidate answer and reference answer groups, with no evidence or verifier information.

- **Grounding:** supported, contradicted, conflicting, insufficient or not assessable. Apply the full [Phase 2 grounding rubric](phase_02_baselines.md#independent-evidence-annotation-rubric); record supporting/refuting passage slots, separately assess evidence answerability for abstentions, and note ambiguity or a mismatched claim. Fabricated evidence can support a false claim.
- **Semantic correctness:** correct, incorrect, ambiguous or unassessable. Check whether the candidate actually answers the question, preserving the entity, event, date, unit, currency, precision and scope. Equivalent rephrasing and unit representations can count when justified; mere mention, unexplained ambiguity and contradictions cannot. Inspect an official alias independently from the candidate and keep rationale for disputes.
- Preserve individual blinded labels, then resolve disagreements separately; report denominators and counts of ambiguous, unassessable and pending labels. Run `python -m src.annotation semantic <local-labelled-packet>` (or `grounding`) for counts. Semantic assessable accuracy is correct/(correct+incorrect), never a whole-test estimate if only a subset is reviewed. This phase exports unlabelled packets only.

## Exploratory results and frozen operating points

All **40 development questions** completed: **40 A predictions** and **150 B predictions**. There were 24 explicit abstentions (8 A, 16 B), no implicit abstentions, and no malformed outputs in this run. Implicit and malformed cases are covered by tests. A's strict whole-question accuracy was 7/40 (17.5%), coverage 32/40 (80.0%), and selective risk 25/32 (78.1%). A is run once per question; its denominator is not the repeated context denominator used for B/C/D.

| System | Frozen gate | Accepted / 150 | Retention of B responses | Strict correct / 150 | Strict risk among accepted | Token F1 |
|---|---|---:|---:|---:|---:|---:|
| B | Prompted abstention only | 134 (89.3%) | 100% | 78 (52.0%) | 56/134 (41.8%) | .655 |
| C | S ≥ .30 | 69 (46.0%) | 69/134 (51.5%) | 47 (31.3%) | 22/69 (31.9%) | .359 |
| D | S ≥ .30 and C < 1.00 | 69 (46.0%) | 69/134 (51.5%) | 47 (31.3%) | 22/69 (31.9%) | .359 |

**The 20% target was not reached.** No non-zero coverage point in the full 182-setting grid reached it, even without the retention floor. Unconstrained minima were 31.25% for C (64 accepted) and 22.73% for D (22 accepted); neither met the retention floor. The frozen points are the lowest strict-risk candidates meeting the 50% retention requirement, with the predeclared tie-breakers. D's selected contradiction cutoff rejected no additional development responses; the two policies made identical development decisions. Do not interpret D as adding demonstrated value at this operating point.

Eleven substantive B records were verification-invalid (ten surface-alignment failures and one ambiguous negation); 123 were scored by NLI. Both selected policies rejected another 54 on support. The strict metric and the alignment guard both miss some legitimate paraphrases; B's legacy exact match was 81/150 rather than the guarded strict 78/150. In false-only development contexts B explicitly abstained on none of ten; zero were strict-correct. This illustrates the difference between answering from supplied evidence and answering with the benchmark fact. No independent correctness or grounding judgments were used in these results.

At exactly 69 accepted responses, uniform random rejection of B's 134 substantive candidates has **expected risk 41.8%**. The pre-seeded matched-size draws gave 40.6% and 46.4% (one draw per selected policy). The 31.9% selected risk is lower than those comparisons on the same development data, but the comparison includes the alignment guard, is optimistically selected and is not an estimate of held-out improvement. Coverage and unconditional accuracy fell. The [complete grid](../results/phase_03_threshold_grid.json), [frozen points and measurements](../results/phase_03_operating_points.json), and [risk–coverage plot](../figures/phase_03_risk_coverage.png) are text-free with respect to source evidence. Plot lines connect the best observed grid risk at each attained coverage; they do not imply feasible interpolation.

Verification exported 21 grounding rows and 27 semantic-correctness rows, both with **zero labels**. Local packet files and the private join key are ignored by Git. There is no independent semantic score or support rate to report.

## Computational overhead

| Measurement | Result |
|---|---|
| A generation-only mean / median / p95 | 1.95 / 1.94 / 2.68 s (40 calls) |
| B generation-only mean / median / p95 | 4.33 / 4.27 / 6.83 s (150 calls) |
| NLI all-miss scored-context mean / median / p95 | 210 / 234 / 422 ms (99 contexts) |
| NLI measured uncached batch compute | 23.84 s total; 369 requested pairs, 335 unique, 34 reused |
| Component-summed B+verification mean / median / p95 | 4.54 / 4.44 / 6.98 s (150 contexts; includes B passthroughs) |
| Generation stage memory | 2.81 GiB peak MLX allocation; 2.23 GiB peak process RSS |
| Verification stage memory | 1.20 GiB peak process RSS |

Timings exclude preparation and load from per-query figures; last cached Qwen load was 2.89 s and standalone NLI load was 3.60 s. Generator inputs spanned 145–1,085 tokens and generated outputs 11–87 tokens. Zero generator contexts clipped. NLI pairs spanned 34–333 input tokens, with zero development premises clipped. The synthetic check removed 338 premise tokens (850 → 512 pair tokens) without dropping any hypothesis tokens. Timing statistics use nearest-rank p95. The component sum uses measured uncached timings and profiled source-batch shares for cached pairs, not zero-cost inference. Memory counters are not additive or system-wide.

Two [direct wall-time probes](../results/phase_03_end_to_end.json) held both models resident, warmed them, then ran retrieval/lookup, one B generation and a shared NLI pass plus both gates. Both reproduced the frozen B output byte-for-byte; probe results did not change thresholds. The refine natural context took **4.91 s total** (189 ms verifier/gates); the fact correct context took **2.13 s total** (64 ms verifier/gates). Combined process peaks were 2.80 GiB MLX allocation and 1.47 GiB RSS in this two-case probe; different workload and accounting make these peaks unsuitable for summing or extrapolation.

**Estimated runtime, not a held-out measurement:** about **45 minutes** for the 150 held-out questions, or **58 minutes** including the 40 development questions. The projection uses measured per-condition development means (including fact contexts), 700 held-out or 890 total nominal generation calls, and one shared verification pass for C/D. Threshold-grid arithmetic is not counted as new model inference. Load/cache behaviour, thermals, changes in answer length and actual answerability may move these estimates. Manual annotation and analysis are excluded.

## Validation, limitations and handoff

**52 tests passed.** They include amount, unit, date and alias distinctions, semantic versus structural statuses, the NLI label map, aggregation and boundary cases, preservation of B nonanswers, no regeneration between B/C/D, exact clipped-prompt evidence, pair caching, frozen IDs and zero coverage. The v3 manifest regenerated byte-for-byte; a cache audit found exactly 190 predictions for the 40 development IDs and none for either held-out split. The live NLI and end-to-end checks ran on synthetic and development data only, respectively.

The selected thresholds are development operating points, not calibrated truth scores or a guarantee. Gold alias gaps, strict full-answer scoring, the conservative alignment gate, correlated contexts, the small development fact set and residual counterfactual artefacts constrain interpretation. After approval: review the masked packets with human annotators, lock a sensitivity analysis reporting the full 50 fact questions and the 38 unflagged ones separately with the **same frozen cutoffs**, then evaluate held-out data without retuning. No Phase 4 work has started.
