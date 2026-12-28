"""Pinned RGB loading and deterministic, provenance-only split construction."""
import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

import yaml

from src.evaluation import answer_groups, normalize
from src.retrieval import PooledBM25

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/phase_02.yaml"
MANIFEST = ROOT / "data/phase_02_manifest.json"


def config():
    return yaml.safe_load(CONFIG.read_text())


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def passage_id(text):
    canonical = " ".join(unicodedata.normalize("NFC", text).split())
    return digest(canonical)


def question_key(text):
    return " ".join(re.sub(r"[^\w]+|_", " ", unicodedata.normalize("NFKC", text).casefold()).split())


def contains(text, alias):
    return f" {normalize(alias)} " in f" {normalize(text)} "


def load_rgb(settings):
    rows, passages, sources = {}, {}, {}
    for family in ("refine", "fact"):
        raw = (ROOT / f"data/raw/en_{family}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != settings["dataset_sha256"][family]:
            raise ValueError(f"{family}: unexpected dataset checksum")
        for line in raw.splitlines():
            row = json.loads(line)
            key = f"rgb:{family}:{row['id']:03d}"
            if key in rows or not question_key(row["query"]):
                raise ValueError(f"Duplicate ID or invalid query: {key}")
            row["groups"] = answer_groups(row["answer"])
            fields = ["positive", "negative"] + (["positive_wrong"] if family == "fact" else [])
            sources[key] = {}
            for field in fields:
                docs = row[field]
                if not isinstance(docs, list) or not all(isinstance(doc, str) and doc.strip() for doc in docs):
                    raise ValueError(f"{key}: malformed {field} documents")
                doc_ids = sources[key][field] = []
                for doc in docs:
                    doc_key = passage_id(doc)
                    doc_ids.append(doc_key)
                    passages.setdefault(doc_key, doc)
            rows[key] = row
    return rows, passages, sources


def overlap_audit(rows):
    buckets = defaultdict(list)
    for key, row in rows.items():
        buckets[question_key(row["query"])].append(key)
    exact = [keys for keys in buckets.values() if len(keys) > 1]
    words = {query: set(query.split()) for query in buckets}
    near = []
    for (a, a_ids), (b, b_ids) in combinations(buckets.items(), 2):
        a_words, b_words = words[a], words[b]
        jaccard = len(a_words & b_words) / len(a_words | b_words)
        ratio = SequenceMatcher(None, a, b).ratio()
        if jaccard >= .70 or ratio >= .85:
            near.append({"ids": [a_ids[0], b_ids[0]], "token_jaccard": round(jaccard, 4),
                         "character_similarity": round(ratio, 4)})
    return exact, near


def refine_pool(passages, sources):
    return {doc: passages[doc] for key, fields in sources.items() if key.startswith("rgb:refine:")
            for ids in fields.values() for doc in ids}


def refine_evidence(row, docs, passages, rng):
    positive = set(docs["positive"])
    all_neg = set(docs["negative"])
    neg = sorted(key for key in all_neg - positive
                 if not any(contains(passages[key], alias) for alias in row["groups"][0]))
    removed = sorted(all_neg - set(neg))
    if len(positive) < 3 or len(neg) < 3:
        return None, removed
    clean = rng.sample(sorted(positive), 3)
    missing = rng.sample(neg, 3)
    shared_slot = rng.randrange(3)
    noisy = missing.copy()
    noisy[shared_slot] = clean[shared_slot]
    return {"clean": clean, "noisy": noisy, "missing": missing}, removed


def fact_candidates(row, docs, passages):
    """Conservative surface check; semantic approval is separate."""
    if len(docs["positive"]) != len(docs["positive_wrong"]):
        return [], [], "unaligned_passage_counts"
    aliases = row["groups"][0]
    fake = row["fakeanswer"]
    normalized_fake = normalize(fake)
    if not normalized_fake or any(normalized_fake == normalize(alias) for alias in aliases):
        return [], [], "invalid_fake_answer"
    pairs = []
    for i, (true, false) in enumerate(zip(docs["positive"], docs["positive_wrong"])):
        correct, altered = passages[true], passages[false]
        if (true != false and any(contains(correct, alias) for alias in aliases)
                and not contains(correct, fake) and contains(altered, fake)
                and not any(contains(altered, alias) for alias in aliases)):
            pairs.append(i)
    used = set(docs["positive"]) | set(docs["positive_wrong"])
    blocked_aliases = [*aliases, fake]
    distractors = [i for i, key in enumerate(docs["negative"]) if key not in used
                   and not any(contains(passages[key], alias) for alias in blocked_aliases)]
    if len(pairs) < 2 or not any(
        len({docs["positive"][a], docs["positive"][b], docs["positive_wrong"][a],
             docs["positive_wrong"][b]}) == 4 for a, b in combinations(pairs, 2)
    ):
        return pairs, distractors, "fewer_than_two_distinct_lexically_valid_pairs"
    if not distractors:
        return pairs, distractors, "no_lexically_clean_distractor"
    return pairs, distractors, None


def build_manifest(settings, rows, passages, sources, review):
    seed = settings["seed"]
    exact, near = overlap_audit(rows)
    exclusions = {key: f"exact_duplicate_of:{group[0]}" for group in exact for key in group[1:]}
    for item in near:
        a, b = item["ids"]
        if review["near"].get(f"{a}|{b}") != "distinct":
            exclusions.setdefault(b, f"near_duplicate_or_unresolved:{a}")
    evidence, contamination, fact_screen = {}, {}, {}
    for key, row in rows.items():
        if key in exclusions:
            continue
        docs = sources[key]
        if len(row["groups"]) != 1:
            exclusions[key] = "multiple_required_answer_groups"
        elif key.startswith("rgb:refine:"):
            contexts, removed = refine_evidence(row, docs, passages, random.Random(f"{seed}:{key}"))
            if removed:
                contamination[key] = removed
            if contexts is None:
                exclusions[key] = "fewer_than_three_distinct_passages_after_screen"
            else:
                evidence[key] = {"contexts": contexts}
        else:
            pairs, distractors, reason = fact_candidates(row, docs, passages)
            fact_screen[key] = {"pairs": pairs, "distractors": distractors}
            if reason:
                exclusions[key] = reason
                continue
            decision = review["fact"].get(key)
            if not isinstance(decision, list):
                exclusions[key] = decision or "not_semantically_validated"
                continue
            a, b, d = decision
            if a == b or a not in pairs or b not in pairs or d not in distractors:
                raise ValueError(f"{key}: review indices failed lexical validation")
            correct_a, correct_b = (docs["positive"][i] for i in (a, b))
            false_a, false_b = (docs["positive_wrong"][i] for i in (a, b))
            if len({correct_a, correct_b, false_a, false_b}) != 4:
                raise ValueError(f"{key}: review repeats a passage")
            distractor = docs["negative"][d]
            evidence[key] = {"source_indices": decision, "contexts": {
                "correct": [correct_a, correct_b, distractor],
                "conflicting": [correct_a, false_b, distractor],
                "false_only": [false_a, false_b, distractor],
            }}
    refine = sorted(key for key in evidence if key.startswith("rgb:refine:"))
    fact = sorted(set(evidence) - set(refine))
    targets = settings["splits"]
    n_dev, n_test = targets["refine_dev"], targets["refine_test"]
    rng = random.Random(seed)
    refine_draw = rng.sample(refine, n_dev + n_test)
    fact_draw = rng.sample(fact, min(len(fact), targets["fact_test"]))
    pool = refine_pool(passages, sources)
    retrieval = settings["retrieval"]
    bm25 = PooledBM25(pool, retrieval["k1"], retrieval["b"])
    for key in refine_draw:
        evidence[key]["contexts"]["natural"] = bm25.retrieve(rows[key]["query"], retrieval["top_k"])
    return {
        "seed": seed, "dataset_revision": settings["dataset_revision"],
        "dataset_sha256": settings["dataset_sha256"], "eligible": {"refine": len(refine), "fact": len(fact)},
        "corpus_documents": len(pool), "exact_question_duplicates": exact, "near_question_candidates": near,
        "exclusions": exclusions, "negative_screen_removed": contamination, "fact_screen": fact_screen,
        "splits": {"refine_dev": refine_draw[:n_dev], "refine_test": refine_draw[n_dev:], "fact_test": fact_draw},
        "evidence": {key: evidence[key] for key in refine_draw + fact_draw},
    }
