import argparse
import json
from itertools import product

import numpy as np

from rankfrag.analysis.inference import centered_bootstrap_p
from rankfrag.analysis.metrics import bounds, evaluate
from rankfrag.analysis.summary import pooled_rates, population_scoring_reversal_p
from rankfrag.design import read_subset

CONTEXTS = list(
    product(
        ("F16", "Q8_0", "Q4_K_M", "Q3_K_M"),
        ("T0", "T1", "T4", "T5"),
        ("L", "G-strict", "G-lenient"),
    )
)
BENCHMARKS = ("mmlu", "arc", "hellaswag")
REFERENCE = CONTEXTS.index(("F16", "T0", "L"))
DEPLOY = [index for index, (_, _, score) in enumerate(CONTEXTS) if index > 2 and score == "L"]


def populations(scenario):
    if scenario not in {"paired_null", "offsetting", "sesoi", "double_sesoi"}:
        raise ValueError(f"Unknown scenario {scenario}")
    margins = np.array([0.31, 0.41, 0.51, 0.61, 0.71])
    all_probabilities = []
    for benchmark, shift in enumerate((0.0, 0.04, -0.04)):
        ref = margins + shift
        cells = np.broadcast_to(ref, (len(CONTEXTS), len(ref))).copy()
        cells[1::3] -= 0.03
        if scenario == "offsetting":
            cells[DEPLOY[0] + 1] = ref[::-1] - 0.03
            cells[DEPLOY[1]] = np.linspace(0.53, 0.49, 5) + shift
        if scenario in {"sesoi", "double_sesoi"}:
            # One adjacent swap creates one reversal among ten model pairs per cell.
            counts = (5, 5, 4) if scenario == "sesoi" else (9, 9, 9)
            for index in DEPLOY[: counts[benchmark]]:
                cells[index + 1, 1:3] = cells[index + 1, 1:3][::-1]
        cells[2::3] = cells[1::3] + 0.04
        all_probabilities.append(cells)
    return all_probabilities


def population_contrast(probabilities):
    left, right = np.triu_indices(5, k=1)
    total_strict, total_l = 0, 0
    for cells in probabilities:
        ref_sign = np.sign(cells[REFERENCE, left] - cells[REFERENCE, right])
        signs = np.sign(cells[:, left] - cells[:, right])
        flips = (signs * ref_sign == -1).sum(axis=-1)
        total_strict += sum(flips[index + 1] for index in DEPLOY)
        total_l += flips[DEPLOY].sum()
    return (total_strict - total_l) / (len(probabilities) * len(DEPLOY) * len(left))


def simulated_items(probabilities, n, rng):
    shape = (len(CONTEXTS) // 3, 5, n)
    difficulty = rng.random(n)
    draws = np.where(rng.random(shape) < 0.70, difficulty, rng.random(shape))
    return np.repeat(draws, 3, axis=0) < probabilities[..., None]


def run(scenario, lengths, trials, replicates, seed):
    rng = np.random.default_rng(seed)
    probabilities = populations(scenario)
    counts = {
        "valid": 0,
        "bootstrap_reject": 0,
        "population_reject": 0,
        "bootstrap_joint": 0,
        "population_joint": 0,
    }
    for _ in range(trials):
        results = []
        for p, n in zip(probabilities, lengths, strict=True):
            y = simulated_items(p, n, rng)
            draw = evaluate(y, REFERENCE, replicates=replicates, seed=int(rng.integers(2**32)))
            results.append((CONTEXTS, REFERENCE, draw))
        distributions = {row["scope"]: row["distribution"] for row in pooled_rates(results)}
        difference = distributions["G-strict"] - distributions["L"]
        estimate, resamples = difference[0], difference[1:]
        bootstrap_p = centered_bootstrap_p(estimate, resamples, 0.0)
        exact_p = population_scoring_reversal_p(results)
        counts["valid"] += bool(np.isfinite(bootstrap_p))
        counts["bootstrap_reject"] += bool(bootstrap_p < 0.05)
        counts["population_reject"] += bool(exact_p < 0.05)
        joint = estimate >= 0.03 and bounds(resamples)[0] > 0
        counts["bootstrap_joint"] += bool(joint and bootstrap_p < 0.05)
        counts["population_joint"] += bool(joint and exact_p < 0.05)
    return {
        "scenario": scenario,
        "trials": trials,
        "replicates": replicates,
        "seed": seed,
        "item_counts": lengths,
        "population_contrast": population_contrast(probabilities),
        **counts,
    }


def main():
    parser = argparse.ArgumentParser(description="Stress-test H3 on the v1.1 factorial design.")
    parser.add_argument(
        "--scenario", choices=("paired_null", "offsetting", "sesoi", "double_sesoi"), required=True
    )
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--replicates", type=int, default=399)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()
    if args.trials < 1 or args.replicates < 100:
        parser.error("Use positive trials and at least 100 replicates.")
    lengths = [len(read_subset(b, "core")) for b in BENCHMARKS]
    print(
        json.dumps(run(args.scenario, lengths, args.trials, args.replicates, args.seed)), flush=True
    )


if __name__ == "__main__":
    main()
