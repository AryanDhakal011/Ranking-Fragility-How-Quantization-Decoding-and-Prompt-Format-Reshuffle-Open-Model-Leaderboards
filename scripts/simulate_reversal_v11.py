import argparse
import json

import numpy as np
from simulate_scoring_v11 import BENCHMARKS, CONTEXTS, REFERENCE, simulated_items

from rankfrag.analysis.metrics import bounds, evaluate
from rankfrag.analysis.summary import global_reversal_p, pooled_rates
from rankfrag.design import read_subset


def populations(scenario):
    if scenario not in {"boundary", "sesoi", "double_sesoi"}:
        raise ValueError(f"Unknown H1 scenario {scenario}")
    models = np.array([0.25, 0.38, 0.51, 0.64, 0.77])
    probabilities = []
    for benchmark, shift in enumerate((0.04, 0.0, -0.04)):
        reference = models + shift
        cells = np.broadcast_to(reference, (len(CONTEXTS), len(reference))).copy()
        # The baseline pairs all have nonzero reference gaps. In the boundary
        # scenario, each deployed population is exactly tied across models.
        if scenario == "boundary":
            cells[3:] = 0.50 + shift
        else:
            count = 8 if scenario == "sesoi" else 15
            for start in range(3, 3 + 3 * count, 3):
                cells[start : start + 3, 1:3] = reference[1:3][::-1]
            if scenario == "double_sesoi" and benchmark < 2:
                cells[3:6, 3:5] = reference[3:5][::-1]
        cells[1::3] -= 0.03
        cells[2::3] += 0.02
        probabilities.append(cells)
    return probabilities


def population_dprr(probabilities):
    left, right = np.triu_indices(5, k=1)
    reversals = 0
    for cells in probabilities:
        differences = cells[:, left] - cells[:, right]
        other = np.arange(len(cells)) != REFERENCE
        reversals += np.count_nonzero(differences[REFERENCE] * differences[other] < 0)
    return reversals / (len(probabilities) * (len(CONTEXTS) - 1) * len(left))


def run(scenario, sizes, trials, replicates, seed):
    rng = np.random.default_rng(seed)
    probabilities = populations(scenario)
    rejected = joint = finite = 0
    for _ in range(trials):
        benchmarks = []
        for data, n in zip(probabilities, sizes, strict=True):
            y = simulated_items(data, n, rng)
            result = evaluate(y, REFERENCE, replicates=replicates, seed=int(rng.integers(2**32)))
            benchmarks.append((CONTEXTS, REFERENCE, result))
        p_value = global_reversal_p(benchmarks)
        measures = {
            row["scope"]: row["distribution"]
            for row in pooled_rates(benchmarks)
            if row["scope"] in ("pooled", "headline")
        }
        finite += bool(np.isfinite(measures["pooled"][0]))
        rejected += bool(p_value < 0.05)
        joint += bool(
            p_value < 0.05
            and any(dist[0] >= 0.05 and bounds(dist[1:])[0] > 0 for dist in measures.values())
        )
    return {
        "scenario": scenario,
        "trials": trials,
        "replicates": replicates,
        "seed": seed,
        "item_counts": sizes,
        "population_pooled_dprr": population_dprr(probabilities),
        "finite_pooled": finite,
        "nominal_rejections": rejected,
        "joint_practical_and_interval_passes": joint,
    }


def main():
    parser = argparse.ArgumentParser(description="Calibrate H1 on the v1.1 design.")
    parser.add_argument("--scenario", choices=("boundary", "sesoi", "double_sesoi"), required=True)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--replicates", type=int, default=399)
    parser.add_argument("--seed", type=int, default=20261132)
    args = parser.parse_args()
    if args.trials < 1 or args.replicates < 100:
        parser.error("Use positive trials and at least 100 bootstrap replicates.")
    sizes = [len(read_subset(bench, "core")) for bench in BENCHMARKS]
    print(json.dumps(run(args.scenario, sizes, args.trials, args.replicates, args.seed)), flush=True)


if __name__ == "__main__":
    main()
