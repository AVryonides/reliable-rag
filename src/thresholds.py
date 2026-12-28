"""Deterministic development-only operating point selection."""
from itertools import product

from src.verification import decision


def grid_search(candidates, verified, settings):
    if not candidates or len(candidates) != len(verified):
        raise ValueError("Aligned development candidates and scores are required")
    total = len(candidates)
    baseline = sum(row["semantic_status"] == "substantive" for row in candidates)
    grid = []
    for system, cutoffs in (
        ("C", [(s, None) for s in settings["support"]]),
        ("D", product(settings["support"], settings["contradiction"])),
    ):
        for support, contradiction in cutoffs:
            accepted = [candidate for candidate, scores in zip(candidates, verified)
                        if decision(candidate, scores, support, contradiction) == "substantive"]
            correct = sum(row["correct"] for row in accepted)
            count = len(accepted)
            grid.append({"system": system, "support": support, "contradiction": contradiction,
                         "accepted": count, "correct": correct, "coverage": count / total,
                         "retention": count / baseline if baseline else None,
                         "risk": (count - correct) / count if count else None})
    selected = {}
    for system in ("C", "D"):
        retained = [row for row in grid if row["system"] == system and row["risk"] is not None
                    and row["retention"] >= settings["minimum_retention"]]
        target = [row for row in retained if row["risk"] <= settings["max_selective_risk"]]

        def order(row):
            cutoff = row["support"], -(row["contradiction"] or 0)
            primary = (-row["coverage"], row["risk"]) if target else (row["risk"], -row["coverage"])
            return (*primary, *cutoff)

        pool = target or retained
        selected[system] = {"target_met": bool(target), "point": min(pool, key=order) if pool else None}
    return grid, selected
