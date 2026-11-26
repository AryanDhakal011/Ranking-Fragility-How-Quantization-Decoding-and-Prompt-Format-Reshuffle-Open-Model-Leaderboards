import argparse
import json
from pathlib import Path

import numpy as np

from rankfrag.analysis.metrics import bootstrap_sign_table
from rankfrag.design import read_subset

BENCHMARKS = ("mmlu", "arc", "hellaswag")
QUANTS = ("F16", "Q4_K_M")


def pilot_tensor(root, models, benchmark):
    ids = read_subset(benchmark, "pilot")
    outcomes = []
    for quant in QUANTS:
        cell = []
        for model in models:
            path = root / model / quant / benchmark / "T0__greedy.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            by_id = {row["item_id"]: row for row in rows}
            if len(rows) != len(ids) or set(by_id) != set(ids):
                raise ValueError(f"Incomplete or mismatched pilot items in {path}")
            if any(
                (row["model_id"], row["quant"], row["template"], row["benchmark"])
                != (model, quant, "T0", benchmark)
                or type(row["L_correct"]) is not bool
                for row in rows
            ):
                raise ValueError(f"Inconsistent pilot provenance in {path}")
            cell.append([by_id[item]["L_correct"] for item in ids])
        outcomes.append(cell)
    return np.asarray(outcomes, dtype=np.int8)


def simulate(pilot, n, trials, seed):
    rng = np.random.default_rng(seed)
    left, right = np.triu_indices(pilot.shape[1], k=1)
    # Resample intact outcome vectors to retain item-level dependence across both axes.
    draws = pilot[:, :, rng.integers(pilot.shape[-1], size=(trials, n))]
    rates = pilot.mean(axis=-1)
    pressure_order = np.argsort(np.argsort(rates[0], kind="stable"), kind="stable")
    change = np.linspace(1.0, -1.0, len(pressure_order))[pressure_order, None, None]
    reference = draws[0]
    ref_delta = reference[left] - reference[right]
    ref_wins = (ref_delta > 0).sum(axis=-1)
    ref_losses = (ref_delta < 0).sum(axis=-1)
    for stress in (0.0, 0.03, 0.06):
        base = rates[1, :, None, None]
        target = np.clip(base + stress * change, 0.0, 1.0)
        add = np.maximum(target - base, 0) / np.maximum(1 - base, 1e-12)
        remove = np.maximum(base - target, 0) / np.maximum(base, 1e-12)
        shock = rng.random((trials, n))
        deployed = np.where(draws[1] == 1, shock >= remove, shock < add).astype(np.int8)
        delta = deployed[left] - deployed[right]
        wins, losses = (delta > 0).sum(axis=-1), (delta < 0).sum(axis=-1)
        for interval in (0.95, 0.90):
            table = bootstrap_sign_table(n, interval)
            ref_sign, deployed_sign = table[ref_wins, ref_losses], table[wins, losses]
            count = (ref_sign != 0).sum(axis=0)
            reversal = (ref_sign * deployed_sign == -1).sum(axis=0)
            defined = count > 0
            yield {
                "interval": interval,
                "model_specific_stress": stress,
                "expected_decisive_pairs": float(count.mean()),
                "probability_fewer_than_four": float((count < 4).mean()),
                "undefined_rate": float((~defined).mean()),
                "expected_dprr_given_defined": (
                    float((reversal[defined] / count[defined]).mean()) if defined.any() else None
                ),
            }


def main():
    parser = argparse.ArgumentParser(description="Project decisive counts from disjoint pilot IDs.")
    parser.add_argument("root", type=Path, help="One matched pilot directory, GPU and slot count")
    parser.add_argument("--models", nargs=5, required=True)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--item-counts", nargs=3, type=int)
    args = parser.parse_args()
    if len(set(args.models)) != 5 or args.trials < 1:
        parser.error("Use five distinct models and a positive trial count.")
    sizes = args.item_counts or [len(read_subset(bench, "core")) for bench in BENCHMARKS]
    for index, (benchmark, n) in enumerate(zip(BENCHMARKS, sizes, strict=True)):
        if not n:
            continue
        read_subset(benchmark, "core", prefix=n)
        pilot = pilot_tensor(args.root, args.models, benchmark)
        for result in simulate(pilot, n, args.trials, args.seed + index):
            print(json.dumps({"benchmark": benchmark, "n": n, "trials": args.trials, **result}))


if __name__ == "__main__":
    main()
