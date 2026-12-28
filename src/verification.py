"""Pinned local NLI scoring and inference-free selective policies."""
import time

from src.dataset import ROOT
from src.evaluation import claim_consistency

LABELS = {0: "contradiction", 1: "entailment", 2: "neutral"}


def validate_labels(mapping):
    actual = {int(index): label.casefold() for index, label in mapping.items()}
    if actual != LABELS:
        raise ValueError(f"Unexpected NLI label mapping: {actual}")
    return actual


class CachedPairs:
    """Cache exact ordered (premise, hypothesis) pairs within one scorer instance."""
    def __init__(self, batch_score, batch_size):
        self.batch_score = batch_score
        self.batch_size = batch_size
        self.cache = {}

    def score(self, passages, claim):
        pairs = [(document, claim) for document in passages]
        missing = list(dict.fromkeys(pair for pair in pairs if pair not in self.cache))
        elapsed = 0.0
        for offset in range(0, len(missing), self.batch_size):
            batch = missing[offset:offset + self.batch_size]
            start = time.perf_counter()
            results = self.batch_score(batch)
            duration = time.perf_counter() - start
            if len(results) != len(batch):
                raise ValueError("NLI batch size mismatch")
            elapsed += duration
            for pair, result in zip(batch, results):
                self.cache[pair] = {**result, "source_batch_share_seconds": duration / len(batch)}
        return [self.cache[pair] for pair in pairs], elapsed, len(missing)


class LocalNLI:
    def __init__(self, settings):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        torch.set_num_threads(settings["threads"])
        self.budget = settings["max_tokens"]
        snapshot = (ROOT / ".cache/huggingface/hub" / ("models--" + settings["model"].replace("/", "--"))
                    / "snapshots" / settings["revision"]).resolve(strict=True)
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            snapshot, local_files_only=True, use_safetensors=True,
        ).to(settings["device"]).eval()
        self.labels = validate_labels(self.model.config.id2label)
        self.device = settings["device"]
        self.pairs = CachedPairs(self.batch_score, settings["batch_size"])

    def batch_score(self, pairs):
        premises, claims = zip(*pairs)
        tokenizer = self.tokenizer
        premise_ids = tokenizer(list(premises), add_special_tokens=False, verbose=False)["input_ids"]
        claim_ids = tokenizer(list(claims), add_special_tokens=False, verbose=False)["input_ids"]
        specials = tokenizer.num_special_tokens_to_add(pair=True)
        full_lengths = [len(p) + len(h) + specials for p, h in zip(premise_ids, claim_ids)]
        if any(len(h) + specials >= self.budget for h in claim_ids):
            raise ValueError("Hypothesis leaves no premise budget")
        inputs = tokenizer(list(premises), list(claims), padding=True, truncation="only_first",
                           max_length=self.budget, return_tensors="pt")
        # Verify that truncation left the complete hypothesis token sequence intact.
        for i, hypothesis in enumerate(claim_ids):
            retained = [token for token, side in zip(inputs["input_ids"][i].tolist(),
                                                    inputs.sequence_ids(i)) if side == 1]
            if retained != hypothesis:
                raise ValueError("NLI tokenization changed the hypothesis")
        with self.torch.inference_mode():
            output = self.model(**inputs.to(self.device)).logits.softmax(dim=-1).tolist()
        return [
            {**{self.labels[j]: score for j, score in enumerate(probs)},
             "untruncated_tokens": full,
             "input_tokens": used,
             "premise_tokens_removed": full - used}
            for probs, full, used in zip(output, full_lengths, inputs["attention_mask"].sum(dim=1).tolist())
        ]


def aggregate(scores):
    if not scores:
        raise ValueError("No passages to aggregate")
    return max(row["entailment"] for row in scores), max(row["contradiction"] for row in scores)


def verify_candidate(candidate, pairs):
    if candidate["semantic_status"] != "substantive":
        return {"verification_status": "preserved", "passages": []}
    invalid = claim_consistency(candidate["answer"], candidate["claim"])
    documents = candidate["shown_documents"]
    if invalid or not documents or not all(text.strip() for text in documents):
        return {"verification_status": "invalid", "reason": invalid or "missing_visible_evidence",
                "passages": []}
    try:
        scores, seconds, misses = pairs.score(documents, candidate["claim"])
    except ValueError as exc:
        if str(exc) != "Hypothesis leaves no premise budget":
            raise
        return {"verification_status": "invalid", "reason": "hypothesis_exceeds_token_budget",
                "passages": []}
    support, contradiction = aggregate(scores)
    return {
        "verification_status": "scored", "support": support, "contradiction": contradiction,
        "passages": scores, "nli_uncached_batch_seconds": seconds, "nli_new_pairs": misses,
        "nli_profiled_seconds": (
            seconds if misses == len(scores) else sum(item["source_batch_share_seconds"] for item in scores)
        ),
    }


def decision(candidate, verified, support, contradiction=None):
    """Return a disposition only; never edit evidence, recover or generate a candidate."""
    if candidate["semantic_status"] != "substantive":
        return candidate["semantic_status"]
    if verified["verification_status"] != "scored":
        return "verification_invalid"
    if verified["support"] < support:
        return "rejected_support"
    if contradiction is not None and verified["contradiction"] >= contradiction:
        return "rejected_contradiction"
    return "substantive"
