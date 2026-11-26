"""Stress-test the registered intervals before audited pilot outcomes arrive."""

import argparse
import json

import numpy as np
from check_interval_coverage_v13 import BENCHMARKS, coverage

from rankfrag.design import read_subset


def support(seed, near_ties):
    rng = np.random.default_rng(seed)
    difficulty = rng.normal(0, 0.13, (1, 1, 320))
    offsets = np.arange(5) * (0.01 if near_ties else 0.06)
    reference = 0.44 + offsets
    deployed = reference + [0.04, 0.0, 0.05, -0.03, -0.08]
    probabilities = np.clip(np.stack([reference, deployed])[..., None] + difficulty, 0.02, 0.98)
    shared = rng.random((1, 5, 320))
    shape = probabilities.shape
    draws = np.where(rng.random(shape) < 0.4, shared, rng.random(shape))
    return (draws < probabilities).astype(np.int8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=BENCHMARKS)
    args = parser.parse_args()
    for index, benchmark in enumerate(BENCHMARKS):
        if args.benchmark and benchmark != args.benchmark:
            continue
        n = len(read_subset(benchmark, "core"))
        seed = 20261140 + index
        for near_ties in (False, True):
            population = support(seed, near_ties)
            for result in coverage(population, n, 1000, 2000, seed):
                row = {
                    "benchmark": benchmark,
                    "scenario": "near_ties" if near_ties else "clear_margins",
                    "n": n,
                    "seed": seed,
                    "trials": 1000,
                    "replicates": 2000,
                    **result,
                }
                print(json.dumps(row), flush=True)
