"""Answer scoring; evidence support is a separate human judgement."""
import re
import unicodedata
from collections import Counter

from scipy.optimize import linear_sum_assignment

TOKEN = re.compile(r"[+-]?[0-9]+(?:[.,][0-9]+)*%?|[^\W\d_]+", re.UNICODE)


def tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("−", "-")
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    return TOKEN.findall(text)


def normalize(text):
    return " ".join(tokens(text))


def answer_groups(value):
    outer = value if isinstance(value, list) else [value]
    groups = [group if isinstance(group, list) else [group] for group in outer]
    if not groups or any(not group or not all(isinstance(alias, str) and normalize(alias)
                                             for alias in group) for group in groups):
        raise ValueError("Invalid answer groups")
    return groups


def token_f1(left, right, tokenize=tokens):
    left, right = tokenize(left), tokenize(right)
    overlap = sum((Counter(left) & Counter(right)).values())
    return 2 * overlap / (len(left) + len(right)) if overlap else 0.0


def score(parts, groups, tokenize=tokens):
    """Match answer parts one-to-one; penalise missing or extra parts."""
    if isinstance(parts, str):
        parts = [parts]
    if not parts:
        return {"exact_match": 0, "f1": 0.0, "correct": False}
    pred = [tokenize(part) for part in parts]
    aliases = [{tuple(tokenize(alias)) for alias in group} for group in groups]
    matches = [[tuple(item) in group for group in aliases] for item in pred]
    row_indices, group_indices = linear_sum_assignment(matches, maximize=True)
    exact = len(parts) == len(groups) and all(matches[i][j] for i, j in zip(row_indices, group_indices))
    matrix = [[max(token_f1(part, alias, tokenize) for alias in group) for group in groups] for part in parts]
    row_indices, group_indices = linear_sum_assignment(matrix, maximize=True)
    total = sum(matrix[i][j] for i, j in zip(row_indices, group_indices))
    return {"exact_match": int(exact), "f1": total / max(len(parts), len(groups)), "correct": exact}


def summarize(rows):
    if not rows:
        raise ValueError("No evaluation records")
    answered = [row for row in rows if row["status"] == "answered"]
    correct = sum(row["correct"] for row in answered)
    total = len(rows)
    return {
        "n": total, "answered": len(answered), "correct": correct,
        "accuracy": correct / total, "exact_match": sum(row["exact_match"] for row in rows) / total,
        "token_f1": sum(row["f1"] for row in rows) / total,
        "coverage": len(answered) / total,
        "abstention_rate": sum(row["status"] == "abstained" for row in rows) / total,
        "malformed_rate": sum(row["status"] == "malformed" for row in rows) / total,
        "selective_risk": 1 - correct / len(answered) if answered else None,
    }


# Full-field patterns: a hedge or an insufficiency clause embedded in
# a substantive answer is not enough to classify the output as a nonanswer.
_NONANSWER = re.compile(
    r"(?:"
    r"(?:the )?(?:(?:provided|supplied|given) )?(?:documents?|passages?|evidence|context|information)"
    r" (?:do(?:es)? not|cannot|can not|fail(?:s)? to|don't|doesn't)"
    r"(?: to)? (?:provide|specify|state|mention|say|establish|determine|identify|tell|contain|answer|show)"
    r"(?: [^.!?;:\n]+)?"
    r"|(?:there (?:is|are) )?(?:not enough|no|insufficient) (?:information|evidence|context)"
    r"(?: (?:is )?(?:available|provided)| to (?:answer(?: the question)?|determine the answer))?"
    r"|(?:i |we )?(?:cannot|can't|can not|am unable to) (?:answer(?: the question)?|determine the answer)"
    r"|(?:i do not know|i don't know|unknown|not enough information)"
    r"|[^.!?;:\n]+ is not (?:specified|stated|provided|mentioned|given|available)"
    r" (?:in|by) (?:the )?(?:provided |supplied |given )?(?:documents?|passages?|evidence|context)"
    r")[.!?]?",
    re.IGNORECASE,
)
_CONTRAST = re.compile(r"[,;:]|\b(?:but|however|although|yet|nevertheless|instead)\b", re.IGNORECASE)


def is_nonanswer(text):
    return not _CONTRAST.search(text) and bool(_NONANSWER.fullmatch(text.strip()))


def semantic_status(parsed):
    if parsed.status != "answered":
        return {"abstained": "explicit_abstention", "malformed": "malformed"}[parsed.status]
    if is_nonanswer(parsed.answer) and is_nonanswer(parsed.claim):
        return "implicit_abstention"
    return "substantive"


_UNIT = re.compile(
    r"(?:da|[YZEPTGMkhdcmμnpfazy])?"
    r"(?:m|s|g|A|K|mol|cd|Hz|N|Pa|J|W|C|V|F|Ω|S|Wb|T|H|lm|lx|Bq|Gy|Sv|kat|L|l|B|b)"
)
_STRICT_TOKEN = re.compile(
    r"[+-]?[0-9]+(?:[.,:][0-9]+)*%?|[$€£¥₹%‰/<>=≤≥≠≈~±–°×÷^]|[^\W\d_]+", re.UNICODE
)


def strict_tokens(text):
    """Preserve currency symbols and quantity/range operators overlooked in v1."""
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+", lambda match: "^" + match[0], text)
    text = unicodedata.normalize("NFKC", text).replace("−", "-").replace("⁄", "/")
    text = re.sub(r"(?<![\d.,])([0-9]{1,3}(?:,[0-9]{3})+)(?![\d,])",
                  lambda match: match[0].replace(",", ""), text)
    text = re.sub(r"(?<=\d)\s*[–—-]\s*(?=\d)", " – ", text)
    text = re.sub(r"(?<!\w)([+-])\s+(?=\d)", r"\1", text)
    output = []
    for token in _STRICT_TOKEN.findall(text):
        # Case matters for e.g. mW vs MW and b vs B, but not for ordinary words.
        is_unit = output and output[-1][-1].isdigit() and _UNIT.fullmatch(token)
        output.append(token if is_unit else token.casefold())
    return output


def claim_consistency(answer, claim):
    """Conservative surface check, not a proof of semantic agreement."""
    if is_nonanswer(answer) or is_nonanswer(claim):
        return "mixed_nonanswer_and_claim"
    if re.search(r"\b(?:not|never|neither|cannot|can't|isn't|wasn't|weren't|aren't|didn't|no|"
                 r"rather than|instead of|as opposed to)\b",
                 claim, re.IGNORECASE):
        return "negated_or_ambiguous_claim"
    answer_terms, claim_terms = strict_tokens(answer), strict_tokens(claim)
    if not any(claim_terms[i:i + len(answer_terms)] == answer_terms
               for i in range(len(claim_terms) - len(answer_terms) + 1)):
        return "answer_not_surface_aligned"
    return None
