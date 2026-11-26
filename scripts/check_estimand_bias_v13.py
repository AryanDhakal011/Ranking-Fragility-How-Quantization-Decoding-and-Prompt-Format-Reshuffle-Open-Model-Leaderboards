import argparse
import json
from itertools import product

import numpy as np
from simulate_scoring_v11 import populations, simulated_items

from rankfrag.analysis.scoring import METHODS, RANK_METRICS, scoring_estimates
from rankfrag.design import read_subset

CONTEXTS = list(product(("F16", "Q8_0", "Q4_K_M", "Q3_K_M"), ("T0", "T1", "T4", "T5"), METHODS))
BENCHMARKS = ("mmlu", "arc", "hellaswag")
TRUTH = {"dprr": 0, "weighted_reversal": 0, "tau": 1, "regret": 0, "top1": 1, "any_flip": 0}


def simulate_null(n, rng, scoring_share):
    abilities = np.linspace(0.35, 0.65, 5)
    probability = np.clip(abilities[:, None] + rng.normal(0, 0.12, n), 0.05, 0.95)
    shape = (16, 5, n)

    def response():
        shared = rng.random((5, n))
        draws = np.where(rng.random(shape) < scoring_share, shared, rng.random(shape))
        return draws < probability

    constrained, free = response(), response()
    # Parsers are identical in the no-condition-effect null and use the same completion.
    return np.stack([constrained, free, free], axis=1).reshape(48, 5, n)


def summary(values, truth):
    data = np.asarray(values)
    finite = data[np.isfinite(data)]
    return {
        "truth": truth,
        "mean": float(finite.mean()) if finite.size else None,
        "bias": float(finite.mean() - truth) if finite.size else None,
        "mcse": float(finite.std(ddof=1) / np.sqrt(finite.size)) if finite.size > 1 else None,
        "undefined": int(data.size - finite.size),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Bias only, with independent and shared scoring noise."
    )
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261135)
    parser.add_argument("--offset-only", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    scenarios = (
        (("offsetting_equal_reversals", 0),)
        if args.offset_only
        else (("independent_context_noise", 0), ("shared_scoring_noise", 0.70))
    )
    offsetting = populations("offsetting") if args.offset_only else []
    for name, share in scenarios:
        for index, benchmark in enumerate(BENCHMARKS):
            n = len(read_subset(benchmark, "core"))
            panels, contrasts = {}, {}
            for _ in range(args.trials):
                y = (
                    simulated_items(offsetting[index], n, rng)
                    if args.offset_only
                    else simulate_null(n, rng, share)
                )
                result = scoring_estimates(y, CONTEXTS, replicates=0, seed=args.seed)
                for (policy, method), draws in result.items():
                    for metric in RANK_METRICS:
                        if not args.offset_only:
                            panels.setdefault((policy, method, metric), []).append(draws[metric][0])
                        elif metric not in {"dprr", "tau", "weighted_reversal", "any_flip"}:
                            continue
                        if method != "L":
                            difference = draws[metric][0] - result[policy, "L"][metric][0]
                            contrasts.setdefault((policy, method, metric), []).append(difference)
            for family, estimates in (("estimate", panels), ("G_minus_L", contrasts)):
                for (policy, method, metric), values in estimates.items():
                    print(
                        json.dumps(
                            {
                                "scenario": name,
                                "benchmark": benchmark,
                                "n": n,
                                "trials": args.trials,
                                "seed": args.seed,
                                "family": family,
                                "policy": policy,
                                "method": method,
                                "metric": metric,
                                **summary(values, TRUTH[metric] if family == "estimate" else 0),
                            }
                        )
                    )


if __name__ == "__main__":
    main()
