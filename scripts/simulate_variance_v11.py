import argparse
import json

import numpy as np
from scipy.stats import norm

from rankfrag.analysis.decompose import studentized_variance_contrast
from rankfrag.design import read_subset


def probabilities(share):
    model = np.linspace(0.32, 0.68, 5)[:, None, None, None]
    quant = np.array([-1, -1, 1, 1])[None, :, None, None]
    template = np.array([-1, 1, -1, 1])[None, None, :, None]
    scoring = np.array([0, -1, 1])[None, None, None, :] / np.sqrt(2 / 3)
    interaction = np.array([-1, 1, 0, 1, -1])[:, None, None, None] / np.sqrt(0.8)
    neutral = 0.05 * quant + 0.03 * template + 0.02 * scoring
    scale = np.sqrt(share / (1 - share) * (0.05**2 + 0.03**2 + 0.02**2))
    return model + neutral + scale * interaction * quant


def simulate(targets, sizes, trials, seed):
    rng = np.random.default_rng(seed)
    p_values = np.full((trials, len(sizes)), np.nan)
    for b, (target, n) in enumerate(zip(targets, sizes, strict=True)):
        p = probabilities(target)
        shape = (*p.shape, n)
        for trial in range(trials):
            shared = rng.random(n)
            draws = np.where(rng.random(shape) < 0.75, shared, rng.random(shape))
            y = np.moveaxis(draws < p[..., None], -1, 0)
            estimate, error = studentized_variance_contrast(y)
            if np.isfinite(error):
                p_values[trial, b] = norm.sf(estimate / error)
    calibrated = np.where(np.isfinite(p_values), p_values, 1)
    partial = 2 * np.sort(calibrated, axis=1)[:, 1]
    return {
        "true_rrv": targets,
        "item_counts": sizes,
        "trials": trials,
        "seed": seed,
        "finite_by_benchmark": np.isfinite(p_values).sum(axis=0).tolist(),
        "one_sided_rejections": (p_values < 0.05).sum(axis=0).tolist(),
        "two_sided_95pct_lower_above_margin": (p_values < 0.025).sum(axis=0).tolist(),
        "partial_conjunction_rejections": int((partial < 0.05).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description="Stress-test the v1.1 H2 contrast.")
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    sizes = [len(read_subset(bench, "core")) for bench in ("mmlu", "arc", "hellaswag")]
    for index, targets in enumerate(((0, 0, 0), (0.25, 0.05, 0.05), (0.10, 0.10, 0.10))):
        print(json.dumps(simulate(targets, sizes, args.trials, args.seed + index)), flush=True)


if __name__ == "__main__":
    main()
