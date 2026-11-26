import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from matplotlib.patches import FancyBboxPatch
from plot_estimates import make_figures

parser = argparse.ArgumentParser(description="Build the experiment schematic and result macros.")
parser.add_argument("--processed", type=Path, default=Path("results/processed"))
parser.add_argument("--out", type=Path, default=Path("paper/generated"))
parser.add_argument("--parity-audit", type=Path, default=Path("results/calibration/parity.json"))
parser.add_argument("--audit", type=Path, default=Path("results/calibration/audit-v13.json"))
parser.add_argument(
    "--coverage", type=Path, default=Path("results/calibration/interval-coverage-v13.jsonl")
)
parser.add_argument("--final", action="store_true")
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

figure, axis = plt.subplots(figsize=(3.25, 1.60))
figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
axis.set(xlim=(0, 1), ylim=(0, 1))
axis.axis("off")
boxes = [
    (0.02, 0.60, 0.42, 0.32, "Convert checkpoint\nF16 and GGUF variants"),
    (0.56, 0.60, 0.42, 0.32, "Evaluate shared items\nRaw and chat prompts"),
    (0.56, 0.08, 0.42, 0.32, "Score each response\nConstrained, strict, lenient"),
    (0.02, 0.08, 0.42, 0.32, "Compare rankings\nReversal, agreement, regret"),
]
for x, y, width, height, label in boxes:
    axis.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=.012",
            fc="#eff5f7",
            ec="#315766",
            lw=1,
            mutation_scale=0.14,
        )
    )
    axis.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=6.7)
for start, end in [
    ((0.46, 0.76), (0.54, 0.76)),
    ((0.54, 0.24), (0.46, 0.24)),
    ((0.77, 0.58), (0.77, 0.42)),
]:
    axis.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "lw": 1.0})
figure.savefig(
    args.out / "design.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None}
)
plt.close(figure)

rank_file = args.processed / "rank_metrics.parquet"
if rank_file.exists():
    ranks = pd.read_parquet(rank_file)
    headline = ranks[
        (ranks["quant"] == "Q4_K_M")
        & (ranks["template"] == "T4")
        & (ranks["scoring"] == "G-lenient")
    ]
    labels = {"mmlu": "MMLU", "arc": "ARC-Challenge", "hellaswag": "HellaSwag"}
    panels = (
        ("dprr", "Decisive-pair reversals", True),
        ("weighted_reversal", "Posterior-weighted reversals", True),
        ("tau", "Kendall rank agreement", False),
        ("regret", "Accuracy regret", True),
    )
    chart, axes = plt.subplots(2, 2, figsize=(6.7, 3.55), constrained_layout=True)
    for axis, (metric, title, percent) in zip(axes.flat, panels, strict=True):
        rows = headline[headline["metric"] == metric].set_index("benchmark").reindex(labels)
        for index, (_, row) in enumerate(rows.iterrows()):
            factor = 100 if percent else 1
            if pd.notna(row["value"]):
                axis.hlines(
                    index,
                    factor * row["ci_lo"],
                    factor * row["ci_hi"],
                    color="#336064",
                    linewidth=1.3,
                )
                axis.scatter(factor * row["value"], index, color="#153539", s=18, zorder=3)
            else:
                axis.text(
                    0.04,
                    index,
                    "Undefined",
                    transform=axis.get_yaxis_transform(),
                    fontsize=7,
                    color="#555555",
                    va="center",
                )
        axis.set_title(title, loc="left", fontsize=9)
        axis.set_yticks(list(range(len(labels))), list(labels.values()))
        axis.invert_yaxis()
        axis.tick_params(labelsize=7)
        axis.set_xlabel(
            "Percentage points" if metric == "regret" else "%" if percent else "Tau-b", fontsize=8
        )
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", alpha=0.22)
    chart.savefig(
        args.out / "headline.pdf",
        bbox_inches="tight",
        pad_inches=0.05,
        metadata={"CreationDate": None},
    )
    plt.close(chart)

names = {
    "dprrHeadline": "headline_dprr",
    "weightedHeadline": "headline_weighted_reversal",
    "tauHeadline": "headline_tau",
    "tauHeadlineLo": "headline_tau_lo",
    "tauHeadlineHi": "headline_tau_hi",
    "regretHeadline": "headline_regret",
    "regretHeadlineLo": "headline_regret_lo",
    "regretHeadlineHi": "headline_regret_hi",
    "topHeadline": "headline_top1",
    "scoringContrast": "strict_minus_constrained_dprr",
    "cpuGpuMinAgreement": "cpu_gpu_min_agreement",
    "cpuGpuMaxAgreement": "cpu_gpu_max_agreement",
    "cpuGpuConstrainedDelta": "cpu_gpu_constrained_delta",
    "cpuGpuStrictDelta": "cpu_gpu_strict_delta",
    "cpuGpuLenientDelta": "cpu_gpu_lenient_delta",
    "oneSlotMinAgreement": "one_slot_min_agreement",
    "oneSlotMaxAgreement": "one_slot_max_agreement",
}
metric_file = args.processed / "paper_metrics.parquet"
values = {}
if metric_file.exists():
    metrics = pd.read_parquet(metric_file)
    values = dict(zip(metrics.metric, metrics.value, strict=True))
    for metric in ("tau", "regret"):
        row = metrics.set_index("metric").loc[f"headline_{metric}"]
        values[f"headline_{metric}_lo"] = row["ci_lo"]
        values[f"headline_{metric}_hi"] = row["ci_hi"]
if args.parity_audit.exists():
    parity = json.loads(args.parity_audit.read_text(encoding="utf-8"))["cpu_gpu_Q4_K_M"]
    values["cpu_gpu_min_agreement"] = min(parity["agreement"].values())
    values["cpu_gpu_max_agreement"] = max(parity["agreement"].values())
    for short, field in (
        ("constrained", "L_correct"),
        ("strict", "strict_correct"),
        ("lenient", "lenient_correct"),
    ):
        counts = parity["accuracy_counts"][field]
        values[f"cpu_gpu_{short}_delta"] = (counts["right"] - counts["left"]) / parity["n"]
if args.audit.exists():
    repeat = json.loads(args.audit.read_text(encoding="utf-8"))["parity"]["one_slot_repeat"]
    values["one_slot_min_agreement"] = min(repeat["agreement"].values())
    values["one_slot_max_agreement"] = max(repeat["agreement"].values())
macros = ["% Generated by scripts/make_paper_assets.py"]
missing = []
for macro, key in names.items():
    value = values.get(key)
    if key in values and not pd.notna(value):
        rendered = "not estimable"
    elif value is None:
        missing.append(key)
        rendered = "??"
    else:
        if macro.startswith("tauHeadline"):
            rendered = f"{value:.3f}"
        elif macro.endswith("Delta"):
            rendered = f"{value * 100:+.1f}"
        else:
            rendered = f"{value * 100:.1f}\\%"
    macros.append("\\newcommand{\\" + macro + "}{" + rendered + "}")
(args.out / "macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")
if missing:
    print("Pending result metrics: " + ", ".join(missing))
if args.final and missing:
    raise SystemExit("Final build requires all manuscript results.")

if rank_file.exists():
    agreement = {}
    if args.parity_audit.exists():
        agreement["CPU–GPU (Q4)"] = parity["agreement"]
    if args.audit.exists():
        agreement["GPU repeat (Q4)"] = repeat["agreement"]
    make_figures(args.processed, args.out, agreement)

    registry = yaml.safe_load(Path("configs/models.yaml").read_text(encoding="utf-8"))
    roster = json.loads(Path("configs/artifacts.json").read_text(encoding="utf-8"))["models"]
    models = pd.DataFrame(
        {
            "Model": item["id"].split("/")[-1],
            "Revision": item["revision"][:12],
            "License": item["license"],
            "Precisions": ", ".join(roster[item["id"]]["artifacts"]),
        }
        for item in registry["candidates"] + registry["substitutes"]
        if item["id"] in roster
    )
    accuracy = pd.read_parquet(args.processed / "accuracy_cells.parquet")
    accuracy = accuracy[
        accuracy["quant"].eq("F16") & accuracy.template.eq("T0") & accuracy.scoring.eq("L")
    ].copy()
    accuracy["model"] = accuracy["model"].str.split("/").str[-1]
    frames = {
        "models": models,
        "f16_reference": accuracy[["benchmark", "model", "n_items", "acc", "ci_lo", "ci_hi"]],
        "headline": headline[["benchmark", "metric", "value", "ci_lo", "ci_hi", "denominator"]],
    }
    if args.coverage.exists():
        coverage = pd.read_json(args.coverage, lines=True)
        frames["coverage"] = coverage[
            [
                "benchmark",
                "metric",
                "coverage_given_defined",
                "coverage_all_trials",
                "undefined_draw_fraction",
            ]
        ]
    elif args.final:
        raise SystemExit("Final build requires the pilot-fitted coverage validation.")
    plan_path = Path("prereg/frozen_plan.json")
    if plan_path.exists():
        primary = json.loads(plan_path.read_text(encoding="utf-8"))["primary_rank_estimands"]
        frames["estimands"] = pd.DataFrame(
            {
                "Estimation target": metric,
                "Role": (
                    "Primary rank"
                    if metric in primary
                    else "Exploratory"
                    if metric in {"variance", "probe AUROC", "budget curve"}
                    else "Secondary"
                ),
            }
            for metric in (
                "dprr",
                "weighted_reversal",
                "tau",
                "regret",
                "top1",
                "any_flip",
                "accuracy drop",
                "format failure",
                "scoring contrast",
                "backend noise",
                "variance",
                "probe AUROC",
                "budget curve",
            )
        )
    for name, frame in frames.items():
        frame.to_latex(
            args.out / f"table_{name}.tex",
            index=False,
            escape=True,
            na_rep="Undefined",
            float_format=lambda value: f"{value:.3f}",
        )
