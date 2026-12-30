"""Publication PDF figures from frozen Phase 5 numerical exports."""
import json
import os

from src.dataset import ROOT

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

RESULTS = ROOT / "results"
LABELS = {"B": "RAG B", "guard_only": "Guard only", "C": "C", "D": "D", "D_active": "D-active"}
COLORS = {"B": "#252525", "guard_only": "#6A6599", "C": "#0072B2", "D": "#009E73", "D_active": "#D55E00"}
ORDER = tuple(LABELS)
CONDITIONS = {"refine": ("clean", "noisy", "missing", "natural"),
              "fact": ("correct", "conflicting", "false_only")}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.titleweight": "bold"})


def write(fig, name, caption):
    fig.supxlabel(caption, fontsize=8)
    fig.savefig(ROOT / f"figures/phase_05_{name}.pdf")
    plt.close(fig)


def points(ax, x, records, **kwargs):
    y = np.array([r["estimate"] if r["estimate"] is not None else np.nan for r in records])
    low, high = np.array([r["ci95"] or [np.nan, np.nan] for r in records]).T
    # Draw interval endpoints directly rather than assuming a percentile CI brackets the estimate.
    ax.vlines(x, low, high, color=kwargs.get("color"), linewidth=1.2)
    ax.plot(x, y, "o", markersize=4, **kwargs)


def main():
    stats = json.loads((RESULTS / "phase_05_statistics.json").read_text())["groups"]
    curves = json.loads((RESULTS / "phase_05_risk_coverage.json").read_text())
    phase4 = json.loads((RESULTS / "phase_04_metrics.json").read_text())["metrics"]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained", sharey=True)
    for ax, (family, conditions) in zip(axes, CONDITIONS.items()):
        g = [stats[f"{family}/primary/{c}"] for c in conditions]
        x = np.arange(len(g))
        points(ax, x - .10, [v["matched_A"]["accuracy"] for v in g], color="#707070", label="Closed-book A")
        points(ax, x + .10, [v["policies"]["B"]["accuracy"] for v in g], color=COLORS["C"], label="RAG B")
        ax.set(xticks=x, xticklabels=[c.replace("_", " ") for c in conditions], ylim=(0, 1.03),
               title=f"{family.capitalize()} ({g[0]['questions']} questions)")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel("Strict accuracy (all questions)")
    axes[0].legend(frameon=False)
    write(fig, "accuracy_by_condition", "95% question-cluster intervals. The same closed-book answer is matched to each condition.")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained", sharey=True)
    for ax, family in zip(axes, CONDITIONS):
        g = stats[f"{family}/primary/all"]
        correct = np.array([g["policies"][p]["correct_rate"]["estimate"] for p in ORDER])
        wrong = np.array([g["policies"][p]["incorrect_rate"]["estimate"] for p in ORDER])
        ax.bar(ORDER, correct, color="#0072B2", label="Correct")
        ax.bar(ORDER, wrong, bottom=correct, color="#D55E00", label="Incorrect")
        ax.bar(ORDER, 1-correct-wrong, bottom=correct+wrong, color="#D9D9D9", label="Not returned")
        ax.set(title=f"{family.capitalize()} ({g['questions']} questions; {g['contexts']} contexts)",
               xticks=range(5), xticklabels=LABELS.values(), ylim=(0, 1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel("Share of held-out contexts")
    axes[1].legend(frameon=False, loc="upper right")
    write(fig, "answer_distribution", "All held-out B contexts; nonreturns include abstention, malformed output and verifier rejection.")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), layout="constrained", sharey=True)
    for ax, family in zip(axes, ("refine", "fact", "pooled")):
        subset = [r for r in curves if r["family"] == family]
        for name in ("C", "D"):
            rows = [r for r in subset if r["policy"] == name and not r["frozen"] and r["risk"] is not None]
            ax.scatter([r["coverage"] for r in rows], [r["risk"] for r in rows],
                       color=COLORS[name], s=13, alpha=.30, label=f"{name} grid")
        for r in (r for r in subset if r["frozen"] and r["risk"] is not None):
            markers = {"C": "D", "D": "o", "D_active": "^", "B": "X", "guard_only": "s"}
            ax.scatter(r["coverage"], r["risk"], marker=markers[r["policy"]], s=62,
                       facecolors="none", edgecolors=COLORS[r["policy"]], label=LABELS[r["policy"]])
            if r["policy"] in ("C", "D_active"):
                for base, marker in (("B", "+"), ("guard_only", "x")):
                    y = r["random"][base]
                    if y is not None:
                        ax.scatter(r["coverage"], y, marker=marker, s=35, color="#444444")
        ax.set(title=f"{family.capitalize()} ({ {'refine':100,'fact':50,'pooled':150}[family]} questions)",
               xlim=(0, 1.02), ylim=(0, 1.02), xlabel="Coverage")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel("Selective risk (strict)")
    axes[2].legend(frameon=False, fontsize=7, ncols=2)
    write(fig, "risk_coverage", "Retrospective fixed-grid sweep, not optimisation. + and ×: condition-matched B and guard random risk at C and D-active coverage.")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), layout="constrained", sharey=True)
    comparisons = ("C-B", "C-guard_only", "D-C", "D_active-D")
    names = ("C − B", "C − guard", "D − C", "D-active − D")
    families = ("refine", "fact", "pooled")
    for ax, metric in zip(axes, ("risk", "coverage")):
        for i, family in enumerate(families):
            g = stats[f"{family}/primary/all"]
            records = [g["paired"][name][metric] for name in comparisons]
            y = np.arange(len(records)) + .19 * (i-1)
            lo, hi = np.array([r["ci95"] or [np.nan, np.nan] for r in records]).T * 100
            x = [r["estimate"] * 100 for r in records]
            color = ("#0072B2", "#D55E00", "#555555")[i]
            ax.hlines(y, lo, hi, color=color)
            ax.plot(x, y, "o", color=color, label=f"{family.capitalize()} ({g['questions']} q)")
        ax.axvline(0, color="#888888", linewidth=.8)
        ax.set(yticks=range(4), yticklabels=names, xlabel=f"Change in {metric} (percentage points)")
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=8)
    write(fig, "paired_differences", "Paired 95% question-cluster percentile intervals. Negative risk is favourable; negative coverage is fewer returns.")

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6), layout="constrained", sharey=True)
    for (a, b), subset in zip(axes, ("primary", "unflagged")):
        for ax, metric in ((a, "correct_rate"), (b, "fake_rate")):
            for i, p in enumerate(ORDER):
                g = [stats[f"fact/{subset}/{c}"] for c in CONDITIONS["fact"]]
                points(ax, np.arange(3) + .105 * (i-2), [v["policies"][p][metric] for v in g],
                       color=COLORS[p], label=LABELS[p])
            ax.set(xticks=range(3), xticklabels=["Correct", "Conflicting", "False-only"],
                   ylim=(0, 1.05), title=f"{'All' if subset == 'primary' else 'Unflagged'} {g[0]['questions']} · "
                       f"{'correct' if metric == 'correct_rate' else 'fake'} returns")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        a.set_ylabel("Rate over all cases")
    axes[0, 1].legend(frameon=False, fontsize=8, ncols=2)
    write(fig, "counterfactual_rates", "Strict whole-answer matches; 95% question-cluster intervals. Policies and thresholds unchanged on the unflagged subset.")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained", sharey=True)
    for ax, family in zip(axes, CONDITIONS):
        g = phase4[f"{family}/primary/all_B_contexts"]
        no_nli = g["guard_only"]
        c, d = g["C"], g["D_active"]
        x = np.arange(3)
        prior = (g["B"], no_nli, g["D"])
        after = (no_nli, c, d)
        for offset, field, color, label in ((-.17, "correct_returned", "#0072B2", "Correct removed"),
                                            (.17, "incorrect_returned", "#D55E00", "Incorrect removed")):
            ax.bar(x + offset, [p[field]-q[field] for p,q in zip(prior, after)], .33, color=color, label=label)
        ax.set(xticks=x, xticklabels=["B → Guard", "Guard → C", "D → D-active"],
               title=f"{family.capitalize()} ({g['B']['n']} contexts)")
    axes[0].set_ylabel("Additional returns removed (count)")
    axes[1].legend(frameon=False)
    write(fig, "ablation", "Each step uses identical candidates. The primary D gate removed no additional answers relative to C.")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5), layout="constrained")
    items = [(family, c) for family, conditions in CONDITIONS.items() for c in conditions]
    for ax, field in zip(axes, ("latency_seconds", "verification_overhead_seconds")):
        for i, (family, c) in enumerate(items):
            entry = phase4[f"{family}/primary/{c}"]["C"][field]
            scale = 1 if field == "latency_seconds" else 1000
            ax.hlines(i, entry["median"]*scale, entry["p95"]*scale, color="#0072B2")
            ax.plot(entry["median"]*scale, i, "o", color="#0072B2")
            ax.plot(entry["mean"]*scale, i, "x", color="#D55E00")
        ax.set(yticks=range(len(items)), yticklabels=[f"{f}: {c.replace('_',' ')}" for f,c in items],
               xlim=(0, None), xlabel="Profiled C end-to-end (s)" if field == "latency_seconds" else "Shared NLI overhead (ms)")
        ax.invert_yaxis()
    write(fig, "latency", "Dots: median; crosses: mean; line ends: p95. Each refine condition has 100 cases; each fact condition has 50.")


if __name__ == "__main__":
    main()
