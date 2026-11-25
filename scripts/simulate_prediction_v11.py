import argparse
import json
from itertools import combinations

import numpy as np
from scipy.special import expit

from rankfrag.analysis.predictor import evaluate_predictor

BENCHMARKS = ("mmlu", "arc", "hellaswag")
PAIRS = list(combinations(range(5), 2))
DEPLOYED_CONTEXTS = 45


def generate(seed, signal, shuffle):
    rng = np.random.default_rng(seed)
    rows = []
    left, right = np.asarray(PAIRS).T
    for benchmark in BENCHMARKS:
        strength = np.linspace(0.30, 0.70, 5) + rng.normal(0, 0.05, 5)
        margin = np.abs(strength[left] - strength[right])
        probe_noise = rng.normal(0, 1, (2, 5))
        probe = np.abs(probe_noise[:, left] - probe_noise[:, right]).mean(axis=0)
        pair_effect = rng.normal(0, 0.55, 5)
        shared = rng.normal(0, 0.7, DEPLOYED_CONTEXTS)
        odds = -2.2 - 3 * margin + signal * (probe - probe.mean())
        odds += (pair_effect[left] + pair_effect[right]) / 2
        y = rng.random((len(PAIRS), DEPLOYED_CONTEXTS)) < expit(odds[:, None] + shared)
        if shuffle:
            # A vertex relabeling preserves the correlation graph of overlapping pairs.
            vertices = rng.permutation(5)
            indexes = [PAIRS.index(tuple(sorted(vertices[list(pair)]))) for pair in PAIRS]
            y = y[indexes]
        for index, (a, b) in enumerate(PAIRS):
            for label in y[index]:
                rows.append(
                    {
                        "benchmark": benchmark,
                        "pair": (a, b),
                        "reversal": int(label),
                        "margin": margin[index],
                        "paired_z": margin[index] / (0.024 + 0.008 * probe[index]),
                        "sensitivity": probe[index],
                        "min_probe_z": margin[index] / 0.024 - probe[index],
                        "same_family": int((a, b) == (0, 1)),
                        "size_gap": abs(a - b) / 4,
                    }
                )
    return rows


def gain(rows):
    predictions = evaluate_predictor(rows)
    if len(predictions) != len(BENCHMARKS) * 5 or not all(
        np.isfinite(row["auroc"]) for row in predictions
    ):
        return np.nan
    scores = {
        method: np.mean([row["auroc"] for row in predictions if row["model"] == method])
        for method in ("base_rate", "ci_overlap", "margin", "paired_z", "probe")
    }
    return float(scores.pop("probe") - max(scores.values()))


def main():
    parser = argparse.ArgumentParser(description="Screen H4 point-threshold power before inference.")
    parser.add_argument("--scenario", choices=("shuffled", "smaller", "larger"), required=True)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261133)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("Use a positive trial count.")
    signal = {"shuffled": 0.7, "smaller": 0.35, "larger": 0.7}[args.scenario]
    rng = np.random.default_rng(args.seed)
    estimates = np.array(
        [
            gain(generate(int(seed), signal, args.scenario == "shuffled"))
            for seed in rng.integers(0, 2**32, size=args.trials)
        ]
    )
    finite = np.isfinite(estimates)
    print(
        json.dumps(
            {
                "scenario": args.scenario,
                "trials": args.trials,
                "seed": args.seed,
                "valid_trials": int(finite.sum()),
                "median_gain": float(np.median(estimates[finite])) if finite.any() else None,
                "above_005": int((estimates >= 0.05).sum()),
                "above_010": int((estimates >= 0.10).sum()),
                "interpretation": "Optimistic point-threshold screen with no interval gate",
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
