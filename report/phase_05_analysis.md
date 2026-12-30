# Phase 5 — Paired analysis of frozen held-out results

## Scope and estimands

This analysis reads the approved [700 held-out outcomes](../results/phase_04_outcomes.json) and the [previously declared threshold grid](../results/phase_03_threshold_grid.json). No inference, refitting, split changes or new human labels. The frozen primary C and D and secondary D-active policies are reported as configured; retrospective points are not candidate deployment choices.

The [analysis script](../experiments/phase_05_analysis.py) uses 10,000 percentile bootstrap draws, NumPy seed 42. A draw samples question IDs with replacement and applies one common multiplicity to every condition and policy associated with each question. Pooled draws preserve 100 refine and 50 fact questions. Because each refine question has four B conditions and each fact question three, the pooled estimand weights the 400 and 150 original contexts accordingly, not the two family means equally. Per-condition and sensitivity results stay within their respective question populations. A versus B uses the same question IDs, with one A answer and an equal average of the available B contexts per question; A is not counted as four or three independent predictions.

Strict accuracy and correct-return rate are the same. Incorrect-return rate, coverage and fake-answer return rate use all cases in the applicable pool; selective risk uses returned answers only. The JSON reports point estimates, 2.5/97.5 percentile endpoints, and valid/undefined draw counts. A zero denominator yields null, not zero. Paired risk differences use draws where both operands are defined. For example, on conflicting fact evidence D-active returned only one answer, so 3,640 of 10,000 risk replicates were undefined; the remaining zero-risk replicates are not evidence of population-perfect performance. All intervals are pointwise, not adjusted for multiple comparisons, and do not capture uncertainty from prompt selection, generation or label validity. A zero-width interval for identical policies reflects identical frozen outcomes, not general equivalence.

## Main paired results

All differences below are newer policy minus its comparator; units are percentage points (pp).

| Pool | Contrast | Selective risk difference (95% CI) | Coverage difference (95% CI) |
|---|---|---:|---:|
| Refine, 100 q | C − B | −7.46 [−14.54, −0.75] | −47.25 [−53.00, −41.75] |
| Fact, 50 q | C − B | −1.62 [−6.25, +2.15] | −22.67 [−33.33, −13.33] |
| Fact unflagged, 38 q | C − B | −3.21 [−8.84, +1.55] | −26.32 [−39.47, −14.04] |
| Pooled, 150 q | C − B | −6.08 [−10.64, −1.56] | −40.55 [−45.64, −35.64] |
| Pooled | C − guard only | −4.70 [−9.20, −0.20] | −36.73 [−42.00, −31.64] |
| Pooled | D − C | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Pooled | D-active − D | +3.51 [−1.17, +8.29] | −21.64 [−25.27, −18.00] |

Pooled C vs B reduced incorrect returns by **21.27 pp** [−25.82, −17.09] but reduced strict accuracy by **19.27 pp** [−23.64, −15.09]. Pooled C strict accuracy was **30.18%** [25.82, 34.55], coverage **49.45%** [44.55, 54.00], and risk **38.97%** [31.89, 46.07]. Matched B − A accuracy averaged **+39.50 pp** [32.00, 47.00] on refine and **+27.33 pp** [15.33, 38.67] on fact. The average conceals condition-specific harm: on false-only fact evidence B − A was **−28.00 pp** [−40.00, −16.00]. The [complete machine-readable table](../results/phase_05_statistics.json) includes absolute and paired estimates by condition and family, sensitivity results, rates and undefined replicate counts.

## Does NLI outperform condition-matched rejection?

For each family × condition stratum, if the policy accepts k responses and the appropriate baseline pool has n responses of which w are incorrect, uniform acceptance of k has expected incorrect count k·w/n. Sum expected errors and accepted counts before dividing. A stratum with zero returns contributes zero expected errors; a replicate with zero total returns has undefined risk. Paired bootstrap draws recompute all k, w and n from their sampled questions, not from fixed observed proportions. This comparator isolates condition-mix effects and can also account for the guard, but is not a randomised comparison or a human-grounding evaluation.

| Pooled policy | Observed risk | Comparator pool | Expected matched risk | Observed − expected (95% CI), pp |
|---|---:|---|---:|---:|
| C | 38.97% | Substantive B | 40.22% | −1.25 [−5.46, +2.84] |
| C | 38.97% | Guard-passing | 39.46% | −0.49 [−4.61, +3.49] |
| D-active | 42.48% | Substantive B | 41.14% | +1.35 [−4.70, +7.18] |
| D-active | 42.48% | Guard-passing | 39.97% | +2.51 [−3.26, +8.22] |

The unstratified B random risk is **45.05%**, reproducing all four reference checks. Its 6.08-point gap from C shrinks to 1.25 points after matching condition counts, and to 0.49 points with guard eligibility. Although fixed C selects lower strict risk than fixed B overall, the analysis does **not** establish meaningful additional within-condition discrimination beyond the guard. Condition matching controls one source of selection, not all differences in difficulty or answer style.

## Misleading evidence and failure cases

On false-only evidence, fake returns were **39/50 B**, **32/50 C/D**, **12/50 D-active**. C − B was **−14.00 pp** [−24.00, −6.00]; D-active − D was **−40.00 pp** [−54.00, −26.00]. These are reductions in fake returns per case, not improved correctness among returned answers. Every primary verified return there was a strict fake match (32/32), and D-active also returned only fakes (12/12). On the predeclared unflagged subset counts were **31/38 B**, **24/38 C/D**, **8/38 D-active**; C − B was **−18.42 pp** [−31.58, −7.89]. This sensitivity analysis retains the same policies and does not replace the 50-case primary analysis. Exact matching may miss semantically equivalent fake values.

Failure review draws up to five contexts without replacement within each prespecified failure category, using sorted case IDs and a deterministic seed-42 RNG namespace per category. Categories can overlap and the sample is illustrative. The [ignored local failure file](../results/phase_05_failure_samples.local.json) contains the original evidence, answers, scores and aliases; they are not redistributed here. Categories and observations:

| Category | Eligible contexts | Illustrative review (not independent human labels) |
|---|---:|---|
| Correct answer rejected on support | 101 | Refine 100/natural: multiple passages explicitly give the queried new price, yet maximum entailment was about .002. Refine 099/clean illustrates a correct name with a longer claim adding a score; the verifier scores the claim, not the short answer. |
| Strict-incorrect answer accepted | 106 | Fact 073/conflicting matched the supplied fake despite both high entailment and contradiction. Some accepted strict misses also include extra date or locality information, which should not automatically be called factually wrong. |
| Correct answer rejected by guard | 5 | Refine 163 gives the numeric answer as a digit and uses the equivalent word in the claim; fact 042's ranking expression triggered the surface negation check. These are concrete guard failure modes, not a population-wide false-positive rate. |
| Fake answer accepted under false-only | 32 | In sampled fact 035/false-only, a wrong substituted winner received high entailment and low contradiction. A verifier of evidence support cannot establish that the evidence itself is true. |
| High contradiction under otherwise correct evidence | 43 | Fact 056/correct has two high-entailment passages and an unrelated distractor scored near 1.0 contradiction; fact 009/correct shows a similar mismatch with a different event. A max-over-passages rule can be dominated by a distractor. |
| High-F1 strict miss candidate | 99 | The ordinal in refine 145/natural states the same rank as the numeric alias; refine 014/clean adds the year given in the question to the reference month/day. These sampled equivalences illustrate alias limitations; none was relabelled for the benchmark or counted as a human judgment. |

## Hypothesis assessment

| Hypothesis | Assessment on available evidence |
|---|---|
| Conventional evidence-conditioned RAG improves benchmark accuracy over closed-book generation | **Partially supported.** Matched family averages favour B, but false-only evidence reverses the result, and gains depend on evidence condition. |
| Verification reduces incorrect returns | **Supported on this benchmark and frozen policies**, with large reductions in coverage and correct returns. The development target of 20% selective risk was not achieved. |
| NLI provides rejection quality beyond the guard and condition-specific rejection patterns | **Inconclusive.** The relevant matched comparisons are small and both intervals include zero. |
| Adding contradiction rejection improves the primary operating point | **Unsupported at the frozen cutoff.** C and D never differed. D-active lowers coverage and has higher observed pooled risk; its paired interval does not establish a general increase. |
| Verification protects against false-only misinformation | **Unsupported as a factual-correctness claim.** Every primary verified return was a strict fake match. |
| Verification improves independently judged grounding or semantic correctness | **Inconclusive, pending human annotation.** No labels have been collected. |

## Figures

Vector PDF exports: [closed book vs RAG](../figures/phase_05_accuracy_by_condition.pdf), [answer distributions](../figures/phase_05_answer_distribution.pdf), [risk–coverage by family and pooled](../figures/phase_05_risk_coverage.pdf), [paired confidence intervals](../figures/phase_05_paired_differences.pdf), [counterfactual rates](../figures/phase_05_counterfactual_rates.pdf), [ablation](../figures/phase_05_ablation.pdf), and [latency and overhead](../figures/phase_05_latency.pdf). The [retrospective curve data](../results/phase_05_risk_coverage.json) preserve zero-coverage null risks and both condition-matched comparator values wherever the policy is eligible for the comparator pool. Latency uses observed component profiles from Phase 4; cached NLI is not assigned free inference.

## Independent human evaluation: ready, not executed

From the repository root, run `.venv-phase1/bin/python -m experiments.phase_05_annotate grounding` for the 35 grounding items. Follow the [Phase 4 rubric](phase_04_experiments.md#independent-annotation-instructions); add rationale and relevant passage slots. Then run `.venv-phase1/bin/python -m experiments.phase_05_annotate semantic` in a separate pass for the 45 correctness items. Treat ambiguity and unassessability as labels, not omissions. Use q to save-and-exit, s to defer a case, and `--revisit pNNN` to revise a saved decision. Save occurs after each completed label and rationale, into separate Git-ignored progress files; the original blinded records are never overwritten. The CLI shows only task-specific fields and never opens the mapping while labelling.

Only after both passes are complete may the `summarize` task read the mapping. It joins each sampled candidate to its saved policy dispositions, reports selected/returned/assessable denominators and separate ambiguity or unassessable counts. Each policy reuses the same human judgment on the same candidate. This is a small, stratified, potentially single-annotator sample, not a complete benchmark score. Zero human labels currently exist; no annotated metric or final paper has been produced.

## Validation and limitations

64 tests passed, including family preservation, clustered context pairing, matched random expectations, undefined risk, and the annotation unmasking guard. Sampling uncertainty assumes exchangeable questions within each family, not a representative population of tasks or pretrained models. The fixed retrieval pools, synthetic replacements, official aliases, surface guard and single model stack all limit transfer. No inference was rerun and no frozen artifact was modified. Await human annotation before final grounding or semantic conclusions.
