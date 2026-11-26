import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from rankfrag.analysis.decompose import cross_item_variance, orthogonal_effects
from rankfrag.analysis.inference import format_trends
from rankfrag.analysis.load import assemble, read_grid
from rankfrag.analysis.metrics import bounds, budget_curve, evaluate
from rankfrag.analysis.predictor import evaluate_predictor, predictor_rows
from rankfrag.analysis.scoring import METHODS, RANK_METRICS, scoring_estimates
from rankfrag.analysis.summary import HEADLINE, pooled_rates, split_half
from rankfrag.design import check_freeze

parser = argparse.ArgumentParser(description="Analyze complete, registered greedy result shards.")
parser.add_argument("--raw", type=Path, default=Path("results/raw"))
parser.add_argument("--out", type=Path, default=Path("results/processed"))
parser.add_argument("--quality-reviews", type=Path)
parser.add_argument(
    "--quota-exhausted",
    action="store_true",
    help="Apply the registered missing-block fallback after recording the exhausted quota.",
)
args = parser.parse_args()
plan, manifest = check_freeze()
reviews = json.loads(args.quality_reviews.read_text("utf-8")) if args.quality_reviews else None
exclusions = {} if args.quota_exhausted else None
grids, quality = read_grid(args.raw, manifest, plan, reviews, exclusions=exclusions)
models_yaml = yaml.safe_load(Path("configs/models.yaml").read_text("utf-8"))
registry = {m["id"]: m for m in models_yaml["candidates"] + models_yaml["substitutes"]}
accuracy, ranks, variance, formats, curve, probes, pairs = [], [], [], [], [], [], []
mc_results, noise, excess_flips, corrected_variance, prediction_panels = [], [], [], [], []
format_bootstrap = {}
scoring_rows, scoring_differences, accuracy_drops, robustness = [], [], [], []
matched_contrasts = []
context_draws = {}
for benchmark, grid in grids.items():
    models, settings, contexts, correctness = assemble(benchmark, grid)
    reference = contexts.index(
        ("F16", "G0", "G-lenient") if benchmark == "gsm8k" else ("F16", "T0", "L")
    )
    r = evaluate(
        correctness,
        reference,
        replicates=plan["bootstrap_replicates"],
        seed=plan["seed"] + sorted(grids).index(benchmark),
        interval=plan.get("decisiveness_interval", 0.95),
    )
    deployed = [i for i in range(len(contexts)) if i != reference]
    for i, (quant, template, scoring) in enumerate(contexts):
        common = [benchmark, quant, template, scoring]
        for j, model in enumerate(models):
            values = r["accuracy"][:, i, j]
            accuracy.append([*common, model, correctness.shape[-1], values[0], *bounds(values[1:])])
        if i != reference:
            context_draws.setdefault((quant, template, scoring), []).append((r, i))
            for metric in ("dprr", "weighted_reversal", "any_flip", "tau", "regret", "top1"):
                values = r[metric][:, i].astype(float)
                ranks.append(
                    [
                        *common,
                        metric,
                        values[0],
                        *bounds(values[1:]),
                        r["numerator"][0, i] if metric == "dprr" else None,
                        r["denominator"][0, i] if metric == "dprr" else None,
                        int(np.isfinite(values[1:]).sum()),
                        float((~np.isfinite(values[1:])).mean()),
                    ]
                )
        pair = 0
        for left, model_left in enumerate(models):
            for model_right in models[left + 1 :]:
                ref_sign = r["pair_direction"][0, reference, pair]
                sign = r["pair_direction"][0, i, pair]
                ref_delta = r["wins"][0, reference, pair] - r["losses"][0, reference, pair]
                delta = r["wins"][0, i, pair] - r["losses"][0, i, pair]
                n = correctness.shape[-1]
                pairs.append(
                    [
                        *common,
                        model_left,
                        model_right,
                        ref_delta / n,
                        delta / n,
                        ref_sign != 0,
                        ref_sign * sign == -1,
                        ref_delta * delta < 0,
                    ]
                )
                pair += 1
        base = ("F16", template, scoring)
        if quant != "F16" and base in contexts:
            change = r["accuracy"][:, contexts.index(base)] - r["accuracy"][:, i]
            for j, model in enumerate(models):
                accuracy_drops.append([*common, model, change[0, j], *bounds(change[1:, j])])
    for (model, quant, template), rows in grid.items():
        invalid = [row for row in rows if row["strict_pred"] is None]
        failures = np.asarray([row["strict_pred"] is None for row in rows])
        format_bootstrap[benchmark, model, quant, template] = r["bootstrap_weights"][1:] @ failures
        formats.append(
            [
                benchmark,
                model,
                quant,
                template,
                len(rows),
                len(invalid),
                sum(row["lenient_pred"] is not None for row in invalid),
                sum(row["strict_pred"] is not None and not row["strict_correct"] for row in rows),
                len(invalid) / len(rows),
                *bounds(format_bootstrap[benchmark, model, quant, template] / len(rows)),
            ]
        )
    for strategy, rows in budget_curve(
        correctness[deployed].sum(axis=-1), [contexts[i][0] for i in deployed]
    ).items():
        curve.extend([benchmark, strategy, *row] for row in rows)
    if benchmark != "gsm8k":
        mc_results.append((contexts, reference, r))
        score_results = scoring_estimates(
            correctness,
            contexts,
            common=r,
            replicates=plan["bootstrap_replicates"],
            seed=plan["seed"] + sorted(grids).index(benchmark),
        )
        for (policy, method), result in score_results.items():
            for metric in RANK_METRICS:
                values = result[metric]
                scoring_rows.append(
                    [
                        benchmark,
                        policy,
                        method,
                        metric,
                        values[0],
                        *bounds(values[1:]),
                        result["denominator"][0] if metric == "dprr" else None,
                        float((~np.isfinite(values[1:])).mean()),
                    ]
                )
        for method in METHODS[1:]:
            for metric in RANK_METRICS:
                differences = {
                    policy: score_results[policy, method][metric]
                    - score_results[policy, "L"][metric]
                    for policy in ("leaderboard_practice", "matched_reference")
                }
                practice, matched = (differences[policy] for policy in differences)
                sensitivity = [d[0] for d in differences.values() if np.isfinite(d[0])]
                scoring_differences.append(
                    [
                        benchmark,
                        method,
                        metric,
                        matched[0],
                        practice[0],
                        min(sensitivity, default=np.nan),
                        max(sensitivity, default=np.nan),
                    ]
                )
                if method == "G-strict" and metric == "dprr":
                    matched_contrasts.append(matched)
        if HEADLINE in contexts:
            target = contexts.index(HEADLINE)
            changes = [
                (
                    "prefix",
                    str(fraction),
                    correctness[..., : int(correctness.shape[-1] * fraction)],
                    0.95,
                )
                for fraction in (0.50, 0.75, 1.0)
            ]
            if len(models) >= 3:
                changes.extend(
                    ("leave_one_model_out", model, np.delete(correctness, j, axis=1), 0.95)
                    for j, model in enumerate(models)
                )
            changes.append(("decisiveness", "0.90", correctness, 0.90))
            for sensitivity, selection, data, level in changes:
                estimate = evaluate(
                    data,
                    reference,
                    replicates=plan["bootstrap_replicates"],
                    seed=plan["seed"],
                    interval=level,
                )
                for metric in RANK_METRICS:
                    draws = estimate[metric][:, target]
                    robustness.append(
                        [
                            benchmark,
                            sensitivity,
                            selection,
                            metric,
                            float(draws[0]),
                            *bounds(draws[1:]),
                            estimate["denominator"][0, target],
                            float((~np.isfinite(draws[1:])).mean()),
                        ]
                    )
        half, excess = split_half(correctness, reference, seed=plan["seed"])
        noise.append((benchmark, np.mean(half), *bounds(half)))
        for index in deployed:
            excess_flips.append(
                (benchmark, *contexts[index], np.mean(excess[:, index]), *bounds(excess[:, index]))
            )
        templates = sorted({t for _, t in settings})
        quants = sorted({q for q, _ in settings if all((q, t) in settings for t in templates)})
        order = [
            contexts.index((q, t, s))
            for q in quants
            for t in templates
            for s in ("L", "G-strict", "G-lenient")
        ]
        if len(templates) < 2 or len(quants) < 2:
            continue
        scores = r["accuracy"][:, order].transpose(0, 2, 1)
        values = scores.reshape(-1, len(models), len(quants), len(templates), 3)
        sums, rrv = orthogonal_effects(values)
        total = sum(sums.values())
        for term, ss in sums.items():
            share = np.divide(ss, total, out=np.full_like(ss, np.nan), where=total > 0)
            variance.append(
                [
                    benchmark,
                    ":".join(term),
                    ss[0],
                    share[0],
                    *bounds(share[1:]),
                    "model" in term and len(term) > 1,
                ]
            )
        variance.append([benchmark, "RRV", np.nan, rrv[0], *bounds(rrv[1:]), True])
        item_grids = (
            correctness[order]
            .transpose(2, 1, 0)
            .reshape(-1, len(models), len(quants), len(templates), 3)
        )
        relevant, remaining = cross_item_variance(item_grids, r["bootstrap_weights"])
        share = np.divide(
            relevant, remaining, out=np.full_like(relevant, np.nan), where=remaining > 0
        )
        lo, hi = bounds(share[1:])
        corrected_variance.append(
            {
                "benchmark": benchmark,
                "relevant_ss": relevant[0],
                "remaining_ss": remaining[0],
                "corrected_share": share[0],
                "ci_lo": lo,
                "ci_hi": hi,
            }
        )
        panel = (benchmark, models, contexts, reference, r, registry)
        probes.extend(predictor_rows(*panel))
        prediction_panels.append(panel)

pooled = pooled_rates(mc_results)
distributions = {row["scope"]: row.pop("distribution") for row in pooled}
strict = np.mean(matched_contrasts, axis=0)
pooled_contexts, quant_groups = [], {}


def summarize_panel(group, metric):
    denominator = sum(result["denominator"][:, index] for result, index in group)
    if metric == "dprr":
        numerator = sum(result["numerator"][:, index] for result, index in group)
        draws = np.divide(
            numerator, denominator, out=np.full(len(denominator), np.nan), where=denominator > 0
        )
    else:
        draws = np.mean([result[metric][:, index] for result, index in group], axis=0)
    return draws[0], *bounds(draws[1:]), denominator[0], float((~np.isfinite(draws[1:])).mean())


for (quant, template, scoring), group in sorted(context_draws.items()):
    quant_groups.setdefault((quant, scoring), []).extend(group)
    for metric in RANK_METRICS:
        pooled_contexts.append([quant, template, scoring, metric, *summarize_panel(group, metric)])
quant_rows = [
    [quant, scoring, metric, *summarize_panel(group, metric)]
    for (quant, scoring), group in sorted(quant_groups.items())
    for metric in RANK_METRICS
]
paper_metrics = [
    ("headline_dprr", distributions["headline"][0], *bounds(distributions["headline"][1:])),
    ("strict_minus_constrained_dprr", strict[0], np.nan, np.nan),
]
for metric in ("weighted_reversal", "tau", "regret", "top1"):
    groups = [
        result[metric][:, contexts.index(HEADLINE)]
        for contexts, _, result in mc_results
        if HEADLINE in contexts
    ]
    if groups:
        weighted = np.mean(groups, axis=0)
        paper_metrics.append((f"headline_{metric}", weighted[0], *bounds(weighted[1:])))

prediction_scores = evaluate_predictor(probes)


def prediction_gain(rows):
    by_method = {}
    for row in rows:
        by_method.setdefault(row["model"], []).append(row["auroc"])
    if not by_method or any(
        len(values) != 3 or not np.isfinite(values).all() for values in by_method.values()
    ):
        return np.nan
    return np.mean(by_method.pop("probe")) - max(np.mean(values) for values in by_method.values())


gain = prediction_gain(prediction_scores)
gain_draws = []
if np.isfinite(gain):
    for replicate in range(1, min(399, plan["bootstrap_replicates"]) + 1):
        rows = [
            row
            for panel in prediction_panels
            for row in predictor_rows(*panel, replicate=replicate)
        ]
        gain_draws.append(prediction_gain(evaluate_predictor(rows)))
paper_metrics.append(("heldout_auroc_gain", gain, *bounds(gain_draws)))
args.out.mkdir(parents=True, exist_ok=True)
if exclusions is not None:
    (args.out / "missing_blocks.json").write_text(
        json.dumps(exclusions, indent=2) + "\n", encoding="utf-8"
    )
context_cols = ["benchmark", "quant", "template", "scoring"]
tables = {
    "pooled_rank_metrics": pd.DataFrame(pooled),
    "noise_floor": pd.DataFrame(noise, columns=["benchmark", "mean_flip", "p025", "p975"]),
    "split_half_excess_flips": pd.DataFrame(
        excess_flips, columns=[*context_cols, "mean_excess_flip", "p025", "p975"]
    ),
    "paper_metrics": pd.DataFrame(paper_metrics, columns=["metric", "value", "ci_lo", "ci_hi"]),
    "scoring_estimates": pd.DataFrame(
        scoring_rows,
        columns=[
            "benchmark",
            "policy",
            "scoring",
            "metric",
            "value",
            "ci_lo",
            "ci_hi",
            "decisive_pair_contexts",
            "undefined_fraction",
        ],
    ),
    "scoring_sensitivity": pd.DataFrame(
        scoring_differences,
        columns=[
            "benchmark",
            "scoring",
            "metric",
            "matched_reference",
            "leaderboard_practice",
            "sensitivity_lo",
            "sensitivity_hi",
        ],
    ),
    "accuracy_drops": pd.DataFrame(
        accuracy_drops, columns=[*context_cols, "model", "f16_minus_quant", "ci_lo", "ci_hi"]
    ),
    "robustness": pd.DataFrame(
        robustness,
        columns=[
            "benchmark",
            "sensitivity",
            "selection",
            "metric",
            "value",
            "ci_lo",
            "ci_hi",
            "decisive_pairs",
            "undefined_fraction",
        ],
    ),
    "format_trend": pd.DataFrame(format_trends(formats, format_bootstrap)),
    "ranking_variance_sensitivity": pd.DataFrame(corrected_variance),
    "accuracy_cells": pd.DataFrame(
        accuracy, columns=[*context_cols, "model", "n_items", "acc", "ci_lo", "ci_hi"]
    ),
    "pooled_context_metrics": pd.DataFrame(
        pooled_contexts,
        columns=[
            "quant",
            "template",
            "scoring",
            "metric",
            "value",
            "ci_lo",
            "ci_hi",
            "decisive_pair_contexts",
            "undefined_fraction",
        ],
    ),
    "by_quantization": pd.DataFrame(
        quant_rows,
        columns=[
            "quant",
            "scoring",
            "metric",
            "value",
            "ci_lo",
            "ci_hi",
            "decisive_pair_contexts",
            "undefined_fraction",
        ],
    ),
    "rank_metrics": pd.DataFrame(
        ranks,
        columns=[
            *context_cols,
            "metric",
            "value",
            "ci_lo",
            "ci_hi",
            "numerator",
            "denominator",
            "valid_replicates",
            "undefined_fraction",
        ],
    ),
    "pair_context": pd.DataFrame(
        pairs,
        columns=[
            *context_cols,
            "model_i",
            "model_j",
            "delta_ref",
            "delta_c",
            "decisive_ref",
            "strong_reversal",
            "any_flip",
        ],
    ),
    "decomposition": pd.DataFrame(
        variance, columns=["benchmark", "term", "SS", "share", "ci_lo", "ci_hi", "ranking_relevant"]
    ),
    "format_failure": pd.DataFrame(
        formats,
        columns=[
            "benchmark",
            "model",
            "quant",
            "template",
            "n",
            "invalid",
            "recovered",
            "parseable_error",
            "failure_rate",
            "ci_lo",
            "ci_hi",
        ],
    ),
    "quality": pd.DataFrame(
        quality, columns=["model", "quant", "benchmark", "template", "empty_rate", "truncated_rate"]
    ),
    "budget_curve": pd.DataFrame(
        curve,
        columns=["benchmark", "strategy", "k", "tau_p10", "tau_median", "tau_p90", "valid_repeats"],
    ),
    "predictor_eval": pd.DataFrame(prediction_scores),
}
for name, table in tables.items():
    table.to_parquet(args.out / f"{name}.parquet", index=False)
    print(f"{name}: {len(table)} rows")
