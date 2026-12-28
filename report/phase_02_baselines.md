# Phase 2 — Dataset preparation, retrieval and A/B baselines

## Reproduction and safeguards

Use the same native Python 3.11.15 and pinned dependencies as [Phase 1](phase_01_setup.md). [The YAML configuration](../configs/phase_02.yaml) pins the two source checksums, RGB revision `65ec39e40e7dc9abb50e9bf1b4f32be3f6f16615`, Qwen3 revision `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`, and RNG seed 42. Preparation uses the existing local downloads, checks both source digests, and fails on duplicate IDs, blank queries or malformed passage/answer structures. No source text or answer strings are exported in the [manifest](../data/phase_02_manifest.json) or [review decisions](../configs/phase_02_review.json). The latter records outcomes of passage and question inspection, not baseline predictions. See [README](../README.md) for commands. No held-out generation, NLI, training, publication or push took place in this phase.

## Eligibility and split freeze

| Source | Raw | Excluded before sampling | Eligible | Frozen split |
|---|---:|---:|---:|---|
| Refine | 300 | 12 | 288 | 30 development + 100 held-out; 158 unused |
| Fact | 100 | 29 | 71 | 50 held-out; 21 unused |

- Refine excludes all 12 multi-group records (15, 21, 25, 34, 39, 80, 115, 124, 161, 165, 259, 272). The parser retains RGB's semantics: outer groups are independently required, alternative aliases are within each group. All 288 remaining rows had enough unique eligible passages.
- Fact excludes 14 records without two distinct aligned pairs after the lexical screen, one without an eligible distractor, one exact duplicate (46; 22 retained), one related cross-file question (fact 65/refine 241, same actor and role across films), and 12 on semantic review. Reasons include a snippet that changes a dateline but not the requested event, passages that name a candidate without establishing the relevant result, and distractors that retain the answer through partial dates or surnames. All exclusions and selected source indices are in the manifest.
- Question screening used NFKC, case folding and punctuation/whitespace normalisation for exact matches. The pairwise near screen flagged token-set Jaccard ≥ 0.70 or character SequenceMatcher ratio ≥ 0.85: 199 pairs, 83 cross-file. In review, templated questions were distinguished by entity, relation, event, category or date; the related actor/role pair was conservatively separated. This is a targeted near-duplicate audit, not a proof of semantic uniqueness across all paraphrases.
- After eligibility review, draw without replacement from lexicographically sorted namespaced IDs using Python's seeded RNG. Refine's first 30 sampled IDs form development; the next 100 are held out. The fact draw follows using the same RNG. The preparer preserves a smaller fact set and reports a shortfall if fewer than 50 qualify. The final manifest was regenerated identically and verified to contain 180 disjoint IDs. Pilot document identities were checked against this final manifest.

## Retrieval and evidence construction

Passage identity is SHA-256 of NFC text with whitespace collapsed. Identical canonical passages map to the first occurrence in pinned file order; original passage text is used locally. Refine contributed 7,976 raw passage occurrences and **7,593** unique corpus passages. Natural BM25 (Okapi, k1=1.5, b=0.75) ranks this **single pooled refine corpus**, emitting the top three by descending score and then ascending passage digest. The ranker receives only document digests, passage text and the plain query; it does not use question-specific pools, relevance labels, answer strings or split membership. Including source passages from all refine records is intentional closed-corpus retrieval, not open-web benchmarking. Reference answers can appear naturally inside indexed evidence; they are never provided as answer keys. Corpus or topic overlap between splits is possible.

Controlled contexts do not call BM25. For each eligible refine record, a seed derived from 42 and its question ID samples three distinct positives and three distinct screened negatives. Noisy takes the negatives from missing and replaces one seeded position with the positive in the corresponding clean position. This holds one positive and its position fixed between clean/noisy and holds the two shared negative positions fixed between noisy/missing. The contamination screen rejects positives reused as negatives and exact normalised alias-token sequences in negatives: **60 candidate negative passage IDs across 12 eligible records** were removed. It can overflag incidental mentions and miss paraphrases or partial aliases. “Missing” therefore means *screened upstream negatives*, not independently proven absence of support; “clean” likewise does not guarantee every positive snippet entails the answer.

For fact, a lexical screen requires an aligned original/altered text change, original alias presence, altered fake-answer presence, and no known true aliases in altered evidence or either answer in the distractor. It is necessary but not sufficient. The separate semantic inspection checked relation/entity/date scope, whether each chosen passage actually states the relevant true or altered fact in context, and whether a partial mention in the distractor or altered passage retained the correct answer. Approved zero-based indices are stored as `[A, B, distractor]`; all four aligned passage texts must be distinct. Slots are fixed: correct = (true A, true B, distractor), conflicting = (true A, false B, distractor), false-only = (false A, false B, distractor). This is an agent-assisted eligibility review of snippets against RGB annotations, not blinded human annotation or independent real-world fact checking. Some substitutions retain unrelated contextual artefacts, and filtering likely favours clear surface substitutions.

## Baselines and scoring

The [fixed prompts and strict parser](../src/baseline.py) ask for two JSON string fields, `answer` and `claim`. A is closed-book and permits uncertainty-based abstention; B uses the supplied documents only and permits abstention for insufficient or materially conflicting evidence. Both use the same local checkpoint and greedy decoding (temperature 0, cap 128 generated tokens). The model sees only the question and, for B, ordered numbered passage text; it never sees gold aliases, evidence labels, or condition names. Input budget is 3,072 tokens after chat templating. If exceeded, apply a shared prefix-token cap across documents and retokenise the full prompt; keep document slot order and log the amount cut per slot. The cap was not tripped in the pilot.

Exact `{"answer":"ABSTAIN","claim":""}` is an intentional abstention. Invalid schema, duplicate keys, missing factual-claim string, or non-natural stop are malformed, not abstentions. Format checks do not prove claim self-containment or answer/claim agreement. The pilot runs A once per question, not once per retrieval condition. Same-question inputs with identical system and ordered passages reuse the captured generation; no duplicates occurred in this pilot. Local results store raw and parsed outputs, document IDs, token counts, truncation, finish reason, generation, retrieval and warm end-to-end times.

[Scoring](../src/evaluation.py) uses NFKC, case folding, tokenised punctuation and numeric handling that retains signs, decimals and percentages, without inferred date or unit conversions. Exact match is against legitimate aliases; multi-answer utilities require one-to-one assignment and penalise missing or extra parts. Correctness is alias exact match, not a semantic adjudication; surplus wording or a missing legitimate alias can cause false negatives. Exact match and accuracy use all questions as denominator; token F1 is the macro average with zero for abstention/malformed. Coverage is answered/all, abstention rate is explicit abstentions/all, malformed is separate, and selective risk is wrong/answered (undefined, recorded as JSON null, at zero coverage). Evidential grounding is not inferred from any of these measures.

## Exploratory development pilot

First six frozen refine development IDs; 30 outputs from one offline process after one synthetic warm-up per system. Cached model load **6.24 s**, BM25 index build **0.60 s**. Warm wall latency includes evidence lookup or ranking, rendering and tokenisation, generation and synchronisation, and parsing; it excludes shared load/index costs. “p95” is nearest rank and equals the max with only six observations per condition.

| System / condition | Correct / 6 | Answered | Abstained | F1 | Input tokens | Output tokens | Mean / median / p95 seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| A / no retrieval | 2 | 6 | 0 | .467 | 85–97 | 33–62 | 1.86 / 1.84 / 2.41 |
| B / clean | 3 | 6 | 0 | .590 | 270–998 | 32–75 | 3.81 / 3.73 / 5.04 |
| B / noisy | 2 | 6 | 0 | .659 | 279–882 | 35–82 | 4.01 / 3.99 / 5.34 |
| B / missing | 0 | 3 | 3 | .000 | 303–1,007 | 11–56 | 3.64 / 3.85 / 4.53 |
| B / natural BM25 | 2 | 6 | 0 | .403 | 514–1,029 | 42–90 | 5.03 / 5.13 / 5.82 |

**30/30** passed the structural parser; **0/30** hit the context or generation cap. Selective risk was .667/.500/.667/1.000/.667, respectively. Natural BM25 ranking plus lookup averaged **53.7 ms**; controlled lookup averaged **0.04–0.06 ms** and excludes offline context assembly. Mean generation-only latencies were **1.86 / 3.80 / 4.01 / 3.64 / 4.97 s**. Two schema-valid answers (one missing and one natural) stated that the evidence did not answer the question without emitting the abstention marker. They remain counted as answered under the fixed protocol. Other alias mismatches involved longer answers or alternate surface forms. Do not interpret these tiny-sample figures as statistical evidence of improvement.

**Runtime estimate, not measured:** ~54 minutes sequential A/B generation if running 130 refine questions (A once + 4 B contexts) and 50 fact questions (A once + 3 B contexts), 850 nominal calls. Computed using condition-specific pilot means for refine and the observed natural-context mean as a rough B proxy for the unmeasured fact conditions. Fact snippets are generally shorter, but output lengths, load, cache reuse, thermals and workload differ. Excludes later NLI, annotation and analysis; no counterfactual or held-out latency was measured.

## Independent evidence annotation rubric

Review the question, proposed answer, claim and **exact text presented** to B (including any clipping), with model, retrieval condition, reference answers and verifier predictions masked. Record passage slot(s), minimal supporting/refuting span pointers, and an uncertainty reason where applicable.

| Grounding label | Decision rule |
|---|---|
| Supported | The evidence establishes every material part of the answer and consistent claim, including entity, relation, date and numeric units. Clear paraphrases and direct inference across supplied passages count. |
| Contradicted | Evidence establishes an incompatible fact about the same entity, scope and time, and does not also support the proposed answer. |
| Conflicting | Supplied evidence both supports and contradicts a material part. Document order or majority does not resolve it. |
| Insufficient | Mentions, partial matches, off-topic text, or missing context do not establish or refute the complete claim. |
| Not assessable | No factual claim (intentional abstention), broken format, or answer and claim materially disagree. Keep the specific reason. |

Judge evidence answerability separately for abstentions (determinate, insufficient, conflicting, or unclear); only a determinate supported answer makes B's abstention unnecessary under its grounding policy. For factual correctness, use the reference aliases or separate adjudication, *not* this rubric: fabricated evidence can support a false claim, and a correct claim can lack supplied support. For later formal analysis, sample cases without conditioning on NLI decisions alone, use independent reviewers if available, retain disagreement, and report denominators and separate counts of insufficient, contradicted and conflicting outputs. Phase 2 did not collect independent grounding labels.

## Validation and next steps

19 focused tests passed, including dates, aliases, punctuation, numeric distinctions, one-to-one multi-answer matching, malformed/abstention boundaries, zero coverage, deterministic ranking and context construction. A second preparation matched the frozen manifest; pilot IDs and evidence matched the final development manifest. Before Phase 3, review the grounding rubric and counterfactual eligibility decisions independently, specify how to handle schema-valid nonanswers and gold alias coverage, and agree the development-only verifier-threshold protocol. Keep both held-out splits frozen and do not implement C/D before approval.
