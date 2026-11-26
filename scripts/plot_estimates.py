"""Generate the registered result figures from processed estimates."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

QUANTS = ["F16", "Q8_0", "Q4_K_M", "Q3_K_M"]
SCORERS = ["L", "G-strict", "G-lenient"]
BENCHMARKS = {
    "mmlu": "MMLU",
    "arc": "ARC-Challenge",
    "hellaswag": "HellaSwag",
    "gsm8k": "GSM8K",
}
STYLES = [("#222222", "o", "-"), ("#0072B2", "s", "--"), ("#D55E00", "^", ":")]
QUANT_X = {value: index for index, value in enumerate(QUANTS)}


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def finish(ax, ylabel):
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)


def interval_points(ax, x, rows, style, label):
    color, marker, line = style
    ax.vlines(x, rows["ci_lo"], rows["ci_hi"], color=color, linewidth=1)
    ax.plot(x, rows["value"], marker=marker, linestyle=line, color=color, label=label)


def make_figures(processed: Path, out: Path, calibration):
    def table(name):
        return pd.read_parquet(processed / f"{name}.parquet")

    pooled = table("pooled_context_metrics")
    ranks = table("rank_metrics")
    benchmark_panels = [
        (BENCHMARKS.get(b, b), rows) for b, rows in ranks.groupby("benchmark", sort=True)
    ]
    fig, axes = plt.subplots(
        len(benchmark_panels) + 1,
        3,
        figsize=(8, 2 * (len(benchmark_panels) + 1)),
        layout="constrained",
    )
    for panels, (name, frame) in zip(axes, [("Pooled", pooled), *benchmark_panels], strict=True):
        for ax, scorer in zip(panels, SCORERS, strict=True):
            rows = frame[frame.metric.eq("tau") & frame.scoring.eq(scorer)]
            grid = rows.pivot(index="quant", columns="template", values="value").reindex(QUANTS)
            heat = ax.imshow(grid, cmap="cividis", vmin=-1, vmax=1, aspect="auto")
            ax.set_xticks(range(len(grid.columns)), grid.columns)
            ax.set_yticks(range(len(QUANTS)), QUANTS)
            ax.set_title(f"{name} · {scorer}", fontsize=9)
            for y, x in np.ndindex(grid.shape):
                value = grid.iat[y, x]
                if np.isfinite(value):
                    ax.text(
                        x,
                        y,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="black" if value > 0.20 else "white",
                    )
    fig.colorbar(heat, ax=axes.ravel(), label="Kendall tau-b", shrink=0.65)
    save(fig, out, "kendall_heatmaps")

    quantized = table("by_quantization")
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.6), layout="constrained")
    for ax, (metric, label) in zip(
        axes,
        (
            ("dprr", "Decisive-pair reversal rate"),
            ("weighted_reversal", "Weighted reversal rate"),
            ("regret", "Leaderboard-choice regret"),
        ),
        strict=True,
    ):
        for idx, (scorer, style) in enumerate(zip(SCORERS, STYLES, strict=True)):
            rows = quantized[quantized.metric.eq(metric) & quantized.scoring.eq(scorer)]
            rows = rows.assign(x=rows["quant"].map(QUANT_X)).sort_values("x")
            interval_points(ax, rows.x + 0.10 * (idx - 1), rows, style, scorer)
        ax.set_xticks(range(len(QUANTS)), QUANTS, rotation=22)
        finish(ax, label)
    axes[-1].legend(frameon=False, fontsize=8)
    save(fig, out, "reversal_regret")

    accuracy = table("accuracy_cells")
    refs = accuracy[
        accuracy["quant"].eq("F16") & accuracy.template.eq("T0") & accuracy.scoring.eq("L")
    ]
    h = accuracy[
        accuracy["quant"].eq("Q4_K_M")
        & accuracy.template.eq("T4")
        & accuracy.scoring.eq("G-lenient")
    ]
    pairs = refs.merge(h, on=["benchmark", "model"], suffixes=("_ref", "_deploy"))
    if not pairs.empty:
        for endpoint in ("ref", "deploy"):
            pairs[f"rank_{endpoint}"] = pairs.groupby("benchmark")[f"acc_{endpoint}"].rank(
                ascending=False, method="average"
            )
        model_order = sorted(pairs.model.unique())
        fig, axes = plt.subplots(
            1, pairs.benchmark.nunique(), figsize=(9, 3.25), squeeze=False, layout="constrained"
        )
        for ax, (bench, rows) in zip(axes[0], pairs.groupby("benchmark", sort=True), strict=True):
            for i, row in enumerate(rows.sort_values("model").itertuples()):
                color, marker, line = STYLES[i % len(STYLES)]
                ax.plot(
                    [0, 1],
                    [row.rank_ref, row.rank_deploy],
                    marker=marker,
                    color=color,
                    linestyle=line,
                    markerfacecolor="white" if i >= len(STYLES) else color,
                    label=f"M{model_order.index(row.model) + 1} {row.model.split('/')[-1]}",
                )
            ax.set_xticks([0, 1], ["Reference", "Headline"])
            ax.set_title(BENCHMARKS.get(bench, bench))
            ax.set_yticks(range(1, len(model_order) + 1))
            ax.invert_yaxis()
            finish(ax, "Rank")
        axes[0, -1].legend(loc="best", fontsize=6, frameon=False)
        save(fig, out, "reference_headline_slope")

    terms = table("decomposition")
    terms = terms[~terms.term.isin(["model", "RRV"])]
    sums = terms.groupby(["benchmark", "ranking_relevant"])["SS"].sum().unstack()
    shares = sums.div(sums.sum(axis=1).replace(0, np.nan), axis=0)
    if not shares.empty:
        fig, ax = plt.subplots(figsize=(5.4, 2.5), layout="constrained")
        stacked = shares.reindex(columns=[False, True], fill_value=0)
        ax.bar(stacked.index, stacked[False], color="#d8d8d8", label="Ranking-neutral")
        ax.bar(
            stacked.index,
            stacked[True],
            bottom=stacked[False],
            color="#315766",
            hatch="///",
            label="Ranking-relevant",
        )
        ax.legend(frameon=False, fontsize=8)
        finish(ax, "Share of variation")
        save(fig, out, "variance_shares")

    formats = table("format_failure")
    summary = formats.groupby(["model", "quant"], as_index=False)[["invalid", "n"]].sum()
    fig, ax = plt.subplots(figsize=(6.55, 3), layout="constrained")
    for idx, (model, rows) in enumerate(summary.groupby("model", sort=True)):
        color, marker, line = STYLES[idx % len(STYLES)]
        rows = rows.assign(x=rows["quant"].map(QUANT_X)).sort_values("x")
        ax.plot(
            rows.x,
            rows.invalid / rows.n,
            marker=marker,
            color=color,
            linestyle=line,
            label=model.split("/")[-1],
            markerfacecolor="white" if idx >= 3 else color,
        )
    ax.set_xticks(range(len(QUANTS)), QUANTS)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    finish(ax, "Strict parse failure rate")
    save(fig, out, "format_failure")

    selected = table("robustness").query("sensitivity == 'leave_one_model_out'")
    if not selected.empty:
        fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), layout="constrained")
        names = sorted(selected.selection.unique())
        for ax, metric in zip(axes, ("tau", "weighted_reversal", "regret"), strict=True):
            for idx, ((b, rows), style) in enumerate(
                zip(selected.groupby("benchmark", sort=True), STYLES)
            ):
                panel = rows[rows.metric.eq(metric)].set_index("selection").reindex(names)
                color, marker, _ = style
                y = np.arange(len(names)) + 0.12 * (idx - 1)
                ax.hlines(y, panel.ci_lo, panel.ci_hi, color=color)
                ax.scatter(panel.value, y, color=color, marker=marker, label=BENCHMARKS.get(b, b))
            ax.set_yticks(range(len(names)), [name.split("/")[-1] for name in names], fontsize=7)
            ax.set_xlabel(metric.replace("_", " ").capitalize())
            ax.grid(axis="x", alpha=0.2)
        axes[-1].legend(frameon=False, fontsize=7)
        save(fig, out, "leave_one_model_out")

    if calibration:
        fig, ax = plt.subplots(figsize=(5.5, 2.8), layout="constrained")
        for idx, (name, agreement) in enumerate(calibration.items()):
            color, marker, _ = STYLES[idx]
            ax.scatter(
                np.arange(3) + 0.10 * idx,
                [agreement[key] for key in ("L_pred", "strict_pred", "lenient_pred")],
                marker=marker,
                color=color,
                label=name,
            )
        ax.set_xticks(range(3), SCORERS)
        ax.set_ylim(0, 1.04)
        ax.legend(frameon=False, fontsize=8)
        finish(ax, "Item-level prediction agreement")
        save(fig, out, "backend_noise")

    budget = table("budget_curve")
    if not budget.empty:
        fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
        for (benchmark, strategy), rows in budget.groupby(["benchmark", "strategy"]):
            color, marker, _ = STYLES[list(BENCHMARKS).index(benchmark) % len(STYLES)]
            label = f"{BENCHMARKS[benchmark]} · {strategy}"
            ax.plot(
                rows.k,
                rows.tau_median,
                color=color,
                marker=marker,
                markevery=0.2,
                linestyle="--" if strategy == "stratified" else "-",
                label=label,
            )
        ax.set_xlabel("Number of evaluated contexts")
        ax.legend(frameon=False, fontsize=7, ncol=2)
        finish(ax, "Median rank agreement")
        save(fig, out, "budget_curve")

    predictors = table("predictor_eval")
    if "auroc" in predictors and predictors.auroc.notna().any():
        fig, ax = plt.subplots(figsize=(6, 2.8), layout="constrained")
        labels = sorted(predictors.model.unique())
        for idx, ((fold, rows), style) in enumerate(
            zip(predictors.groupby("fold", sort=True), STYLES)
        ):
            color, marker, _ = style
            y = np.arange(len(labels)) + 0.13 * (idx - 1)
            ax.scatter(
                rows.set_index("model").reindex(labels).auroc,
                y,
                color=color,
                marker=marker,
                label=BENCHMARKS.get(fold, fold),
            )
        ax.axvline(0.5, color="#555555", linestyle=":")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Held-out AUROC")
        ax.legend(frameon=False, fontsize=7)
        save(fig, out, "predictor_eval")
