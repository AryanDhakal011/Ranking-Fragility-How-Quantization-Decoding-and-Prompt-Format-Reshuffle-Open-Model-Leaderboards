import argparse
import json

import numpy as np
from scipy.special import ndtr, ndtri
from simulate_scoring_v11 import (
    BENCHMARKS,
    DEPLOY,
    REFERENCE,
    populations,
    simulated_items,
)

from rankfrag.analysis.metrics import bootstrap_sign_table, evaluate
from rankfrag.design import read_subset


def reversal_counts(direction):
    reference = direction[:, REFERENCE]
    reversal = direction * reference[:, None, :] == -1
    strict = reversal[:, np.asarray(DEPLOY) + 1].sum(axis=(1, 2))
    constrained = reversal[:, DEPLOY].sum(axis=(1, 2))
    denominator = (reference != 0).sum(axis=1) * len(DEPLOY)
    return strict - constrained, denominator


def delete_one(y, res):
    left, right = np.triu_indices(y.shape[1], k=1)
    delta = np.swapaxes(y.astype(np.int8)[:, left] - y.astype(np.int8)[:, right], 0, 2)
    delta = np.swapaxes(delta, 1, 2)
    wins = res["wins"][0] - (delta == 1)
    losses = res["losses"][0] - (delta == -1)
    table = bootstrap_sign_table(y.shape[-1] - 1)
    return reversal_counts(table[wins, losses])


def lower_bound(point, bootstrap, groups, alpha):
    bootstrap = bootstrap[np.isfinite(bootstrap)]
    if len(bootstrap) < 100 or not np.isfinite(point):
        return np.nan
    influence = np.concatenate(
        [(group.mean() - group) * (len(group) - 1) / len(group) for group in groups]
    )
    if not np.isfinite(influence).all() or not np.any(influence):
        return np.nan
    total = np.square(influence).sum()
    acceleration = np.sum(influence**3) / (6 * total**1.5)
    adjusted_rank = ((bootstrap < point).sum() + 0.5 * (bootstrap == point).sum()) / len(bootstrap)
    trim = 0.5 / len(bootstrap)
    bias = ndtri(np.clip(adjusted_rank, trim, 1 - trim))
    shifted = bias + ndtri(alpha)
    scale = 1 - acceleration * shifted
    if scale <= 0:
        return np.nan
    return float(np.quantile(bootstrap, ndtr(bias + shifted / scale)))


def ratio(numerator, denominator):
    return np.divide(
        numerator, denominator, out=np.full(np.shape(numerator), np.nan), where=denominator != 0
    )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate one paired BCa candidate on the v1.2 grid."
    )
    parser.add_argument(
        "--scenario", choices=("offsetting", "sesoi", "double_sesoi"), default="offsetting"
    )
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--replicates", type=int, default=399)
    parser.add_argument("--seed", type=int, default=20261134)
    args = parser.parse_args()
    sizes = [len(read_subset(benchmark, "core")) for benchmark in BENCHMARKS]
    truth = populations(args.scenario)
    rng = np.random.default_rng(args.seed)
    valid = rejected = joint = 0
    for _ in range(args.trials):
        totals, jackknife = [], []
        for values, n in zip(truth, sizes, strict=True):
            y = simulated_items(values, n, rng)
            res = evaluate(y, REFERENCE, replicates=args.replicates, seed=int(rng.integers(2**32)))
            totals.append(reversal_counts(res["pair_direction"]))
            jackknife.append(delete_one(y, res))
        t, d = np.sum(totals, axis=0)
        estimates = ratio(t, d)
        groups = [
            ratio(t[0] - original[0][0] + numerator, d[0] - original[1][0] + denominator)
            for original, (numerator, denominator) in zip(totals, jackknife, strict=True)
        ]
        point = estimates[0]
        lower = lower_bound(point, estimates[1:], groups, 0.05)
        valid += bool(np.isfinite(lower))
        rejected += bool(lower > 0)
        joint += bool(lower > 0 and point >= 0.03)
    print(
        json.dumps(
            {
                "scenario": args.scenario,
                "trials": args.trials,
                "seed": args.seed,
                "replicates": args.replicates,
                "valid": valid,
                "one_sided_rejections": rejected,
                "joint_rejections": joint,
                "item_counts": sizes,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
