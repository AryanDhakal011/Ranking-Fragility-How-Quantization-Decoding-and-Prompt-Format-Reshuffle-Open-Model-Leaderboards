import argparse
import json
from pathlib import Path

import numpy as np

from rankfrag.analysis.metrics import bounds, evaluate
from rankfrag.design import file_sha256, read_subset

BENCHMARKS = ("mmlu", "arc", "hellaswag")
METRICS = ("tau", "regret", "top1", "dprr", "weighted_reversal", "any_flip")


def read_scores(root, models, benchmark, quant, template, field, count):
    ids = read_subset(benchmark, "pilot")[:count]
    outcomes = []
    for model in models:
        path = root / model / quant / benchmark / f"{template}__greedy.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        observed = {row["item_id"]: row[field] for row in rows}
        if (
            len(rows) != len(ids)
            or set(observed) != set(ids)
            or any(type(value) is not bool for value in observed.values())
        ):
            raise ValueError(f"Pilot item vector does not match {path}")
        outcomes.append([observed[item] for item in ids])
    return np.asarray(outcomes, dtype=np.int8)


def fit(root, models, benchmark, rule):
    pilot = root / "pilot"
    guard = root / f"guard/results/pilot/cuda/1/prefix-6/mc-stop-{rule}-cap-64"
    # The 60-item T0 panel supplies precision dependence. The six-item
    # selected-arm T4 panel adds evidence from the actual headline context.
    panels = [
        np.stack(
            [
                read_scores(pilot, models, benchmark, "F16", "T0", "L_correct", 60),
                read_scores(pilot, models, benchmark, "Q4_K_M", "T0", "lenient_correct", 60),
            ]
        ),
        np.stack(
            [
                read_scores(guard, models, benchmark, "F16", "T0", "L_correct", 6),
                read_scores(guard, models, benchmark, "Q4_K_M", "T4", "lenient_correct", 6),
            ]
        ),
    ]
    return np.concatenate(panels, axis=-1)


def population_truth(support):
    # Use exact integer support counts for ties and a lexicographic winner.
    counts = support.sum(axis=-1)
    left, right = np.triu_indices(counts.shape[1], k=1)
    signs = np.sign(counts[:, left] - counts[:, right])
    orders = signs != 0
    agreeing_scale = np.sqrt(orders[0].sum() * orders[1].sum())
    reversals = int((signs[0] * signs[1] == -1).sum())
    comparable = int(orders[0].sum())
    winner = int(counts[0].argmax())
    regret = counts[1].max() - counts[1, winner]
    return {
        "tau": float((signs[0] * signs[1]).sum() / agreeing_scale) if agreeing_scale else None,
        "regret": float(regret / support.shape[-1]),
        "top1": float(regret == 0),
        "dprr": reversals / comparable if comparable else None,
        "weighted_reversal": reversals / comparable if comparable else None,
        "any_flip": reversals / len(left),
    }


def coverage(support, n, trials, replicates, seed):
    truth = population_truth(support)
    contexts, models, size = support.shape
    patterns, frequencies = np.unique(support.reshape(-1, size), axis=1, return_counts=True)
    patterns = patterns.reshape(contexts, models, -1)
    probabilities = frequencies / size
    rng = np.random.default_rng(seed)
    accum = {
        metric: {"finite_intervals": 0, "covered": 0, "dropped_draws": 0} for metric in METRICS
    }
    for _ in range(trials):
        # Sampling frequencies of intact response vectors is equivalent to sampling item indices.
        sample = rng.multinomial(n, probabilities)
        present = sample > 0
        estimates = evaluate(
            patterns[:, :, present],
            0,
            replicates=replicates,
            seed=int(rng.integers(2**32)),
            item_counts=sample[present],
        )
        for metric in METRICS:
            draws = estimates[metric][1:, 1]
            valid = np.isfinite(draws)
            lo, hi = bounds(draws)
            record = accum[metric]
            record["dropped_draws"] += int((~valid).sum())
            # An undefined point estimate cannot support an interval claim.
            if valid.any() and np.isfinite(estimates[metric][0, 1]):
                record["finite_intervals"] += 1
                if truth[metric] is not None:
                    record["covered"] += int(lo <= truth[metric] <= hi)
    for metric, record in accum.items():
        conditional = (
            record["covered"] / record["finite_intervals"]
            if record["finite_intervals"] and truth[metric] is not None
            else None
        )
        unconditional = record["covered"] / trials if truth[metric] is not None else None
        yield {
            "metric": metric,
            "truth": truth[metric],
            "coverage_given_defined": conditional,
            "coverage_all_trials": unconditional,
            "nominal_band_met": unconditional is not None and 0.92 <= unconditional <= 0.98,
            "undefined_draw_fraction": record["dropped_draws"] / (trials * replicates),
            **record,
        }


def main():
    parser = argparse.ArgumentParser(
        description="Coverage of paired percentile intervals under a pilot fit."
    )
    parser.add_argument("audit_root", type=Path)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261136)
    parser.add_argument("--item-counts", nargs=3, type=int)
    args = parser.parse_args()
    audit_file = args.audit_root / "audit.json"
    audited = json.loads(audit_file.read_text(encoding="utf-8"))
    audit_sha256 = file_sha256(audit_file)
    models = sorted(
        json.loads(Path("configs/artifacts.json").read_text(encoding="utf-8"))["models"]
    )
    sizes = args.item_counts or [len(read_subset(bench, "core")) for bench in BENCHMARKS]
    for index, (benchmark, n) in enumerate(zip(BENCHMARKS, sizes, strict=True)):
        if not n:
            continue
        read_subset(benchmark, "core", prefix=n)
        support = fit(args.audit_root, models, benchmark, audited["stop"]["selected_rule"])
        seed = args.seed + index
        for result in coverage(support, n, args.trials, args.replicates, seed):
            print(
                json.dumps(
                    {
                        "benchmark": benchmark,
                        "source": "audited_pilot",
                        "audit_sha256": audit_sha256,
                        "n": n,
                        "support_n": support.shape[-1],
                        "seed": seed,
                        "trials": args.trials,
                        "replicates": args.replicates,
                        **result,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
