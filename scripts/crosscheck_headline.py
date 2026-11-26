import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, kendalltau

from rankfrag.analysis.load import read_grid
from rankfrag.design import check_freeze


def direction(first, second):
    paired = list(zip(first, second, strict=True))
    wins = sum(left and not right for left, right in paired)
    losses = sum(right and not left for left, right in paired)
    if wins == losses:
        return 0
    discordant = wins + losses
    draws = np.arange(len(paired) + 1)
    probability = np.dot(
        binom.pmf(draws, len(paired), discordant / len(paired)),
        binom.cdf(draws // 2, draws, max(wins, losses) / discordant),
    )
    if probability >= 0.025:
        return 0
    return 1 if wins > losses else -1


def independent_estimates(reference, deployed):
    models = sorted(reference)
    a = [sum(reference[model]) for model in models]
    b = [sum(deployed[model]) for model in models]
    winner = a.index(max(a))
    directions = [
        (direction(reference[x], reference[y]), direction(deployed[x], deployed[y]))
        for x, y in combinations(models, 2)
    ]
    denominator = sum(bool(r) for r, _ in directions)
    return {
        "tau": float(kendalltau(a, b).statistic),
        "regret": (max(b) - b[winner]) / len(reference[models[0]]),
        "dprr": sum(r * d == -1 for r, d in directions) / denominator if denominator else np.nan,
    }, denominator


def main():
    parser = argparse.ArgumentParser(
        description="Independently check frozen headline point estimates."
    )
    parser.add_argument("--raw", type=Path, default=Path("results/raw"))
    parser.add_argument("--processed", type=Path, default=Path("results/processed"))
    parser.add_argument("--quality-reviews", type=Path)
    args = parser.parse_args()
    plan, manifest = check_freeze()
    review = (
        json.loads(args.quality_reviews.read_text(encoding="utf-8"))
        if args.quality_reviews
        else None
    )
    data, _ = read_grid(args.raw, manifest, plan, review)
    results = pd.read_parquet(args.processed / "rank_metrics.parquet")
    results = results[
        (results["quant"] == "Q4_K_M")
        & (results["template"] == "T4")
        & (results["scoring"] == "G-lenient")
    ].set_index(["benchmark", "metric"])
    for benchmark, grid in sorted(data.items()):
        models = sorted({key[0] for key in grid})
        reference = {
            model: [row["L_correct"] for row in grid[model, "F16", "T0"]] for model in models
        }
        deployed = {
            model: [row["lenient_correct"] for row in grid[model, "Q4_K_M", "T4"]]
            for model in models
        }
        estimates, denominator = independent_estimates(reference, deployed)
        for metric, result in estimates.items():
            recorded = results.loc[(benchmark, metric), "value"]
            if not (
                (np.isnan(recorded) and np.isnan(result))
                or math.isclose(result, recorded, rel_tol=0, abs_tol=1e-12)
            ):
                raise ValueError(f"Headline estimate differs for {benchmark} {metric}")
        if results.loc[(benchmark, "dprr"), "denominator"] != denominator:
            raise ValueError(f"Headline decisive denominator differs on {benchmark}")
        print(f"{benchmark}: all three headline metrics and the reversal denominator agree")


if __name__ == "__main__":
    main()
