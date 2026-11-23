import argparse
import json
from itertools import product

import numpy as np

from rankfrag.analysis.decompose import cross_item_variance, orthogonal_effects
from rankfrag.analysis.inference import centered_bootstrap_p
from rankfrag.analysis.metrics import bounds, evaluate
from rankfrag.analysis.summary import paired_rate, population_scoring_reversal_p, ratio

parser = argparse.ArgumentParser(description="Stress-test candidate tests with known truth.")
parser.add_argument("--trials", type=int, default=200)
parser.add_argument("--items", type=int, default=300)
parser.add_argument("--replicates", type=int, default=399)
parser.add_argument("--seed", type=int, default=20261123)
parser.add_argument("--tier1-h2", action="store_true")
parser.add_argument("--h2-only", action="store_true")
parser.add_argument("--h3-paired", action="store_true", help="Stress-test H3 with matched parsers.")
args = parser.parse_args()
if args.replicates < 100 or min(args.trials, args.items) < 1:
    parser.error("Use positive trials/items and at least 100 bootstrap replicates.")
rng = np.random.default_rng(args.seed)


def paired_binary(probabilities):
    shape = (*probabilities.shape, args.items)
    shared = rng.random(args.items)
    draws = np.where(rng.random(shape) < 0.75, shared, rng.random(shape))
    return draws < probabilities[..., None]


def report(label, truth, results, null, practical_margin=None):
    estimates = np.array([row[0] for row in results])
    p_values = np.array([row[1] for row in results])
    lower = np.array([row[2] for row in results])
    valid = np.isfinite(estimates) & np.isfinite(p_values) & np.isfinite(lower)
    n = int(valid.sum())
    print(
        json.dumps(
            {
                "scenario": label,
                "true_effect": truth,
                "null": null,
                "trials": args.trials,
                "items": args.items,
                "replicates": args.replicates,
                "seed": args.seed,
                "valid_trials": n,
                "median_estimate": float(np.median(estimates[valid])) if n else None,
                "p_below_05": int((p_values[valid] < 0.05).sum()),
                "lower_above_null": int((lower[valid] > null).sum()),
                **(
                    {
                        "passed_joint_rule": int(
                            (
                                (estimates[valid] >= practical_margin)
                                & (p_values[valid] < 0.05)
                                & (lower[valid] > null)
                            ).sum()
                        )
                    }
                    if practical_margin is not None
                    else {}
                ),
            }
        ),
        flush=True,
    )


if args.tier1_h2:
    model = np.linspace(0.32, 0.68, 5)[:, None, None, None]
    quant = np.array([-1.0, -1.0, 1.0, 1.0])[None, :, None, None]
    template = np.array([-1.0, 1.0, -1.0, 1.0])[None, None, :, None]
    scoring = np.array([-1.0, 0.0, 1.0])[None, None, None, :] / np.sqrt(2 / 3)
    model_contrast = np.array([-1.0, 1.0, 0.0, 1.0, -1.0])[:, None, None, None] / np.sqrt(0.8)
else:
    model = np.array([0.33, 0.44, 0.55, 0.66])[:, None, None, None]
    quant = np.array([-1.0, 1.0])[None, :, None, None]
    template = np.array([-1.0, 1.0])[None, None, :, None]
    scoring = np.array([-1.0, 1.0])[None, None, None, :]
    model_contrast = np.array([-1.0, 1.0, 1.0, -1.0])[:, None, None, None]
targets = (0.0, 0.05, 0.10, 0.25) if args.h2_only else (0.0, 0.05, 0.25)
for target in (() if args.h3_paired else targets):
    neutral = 0.05 * quant + 0.03 * template + 0.02 * scoring
    effect = np.sqrt(target / (1 - target) * (0.05**2 + 0.03**2 + 0.02**2))
    probabilities = model + neutral + effect * model_contrast * quant
    truth = float(orthogonal_effects(probabilities)[1])
    results, corrected = [], []
    for _ in range(args.trials):
        observations = paired_binary(probabilities)
        weights = (
            rng.multinomial(args.items, np.full(args.items, 1 / args.items), size=args.replicates)
            / args.items
        )
        means = (weights @ observations.reshape(-1, args.items).T).reshape(
            args.replicates, *probabilities.shape
        )
        estimate = float(orthogonal_effects(observations.mean(axis=-1))[1])
        draws = orthogonal_effects(means)[1]
        results.append((estimate, centered_bootstrap_p(estimate, draws, 0.05), bounds(draws)[0]))
        counts = np.vstack([np.ones(args.items), weights * args.items])
        relevant, remaining = cross_item_variance(np.moveaxis(observations, -1, 0), counts)
        contrast = relevant - 0.05 * remaining
        corrected.append(
            (
                contrast[0],
                centered_bootstrap_p(contrast[0], contrast[1:], 0.0),
                2 * contrast[0] - bounds(contrast[1:])[1],
            )
        )
    report(f"H2 RRV {target:.2f}", truth, results, 0.05)
    population_sums, _ = orthogonal_effects(probabilities)
    population_remaining = sum(ss for term, ss in population_sums.items() if term != ("model",))
    report(
        f"H2 corrected contrast {target:.2f}", (truth - 0.05) * population_remaining, corrected, 0.0
    )

if args.h2_only:
    raise SystemExit(0)

contexts = list(product(("F16", "Q4_K_M"), ("T0", "T4"), ("L", "G-strict", "G-lenient")))
matched_l = [i for i, (q, t, s) in enumerate(contexts) if (q, t) != ("F16", "T0") and s == "L"]
matched_strict = [
    i for i, (q, t, s) in enumerate(contexts) if (q, t) != ("F16", "T0") and s == "G-strict"
]
reference = np.array([0.33, 0.44, 0.55, 0.66])
scenarios = (
    ("paired_close_scoring", "paired_offsetting_reversals", "paired_strict_reversal")
    if args.h3_paired
    else ("equal_scoring", "sparse_equal_scoring", "strict_reversal")
)
for scenario in scenarios:
    probabilities = np.broadcast_to(reference, (len(contexts), len(reference))).copy()
    for i, (q, t, s) in enumerate(contexts):
        if q == "Q4_K_M" and scenario == "sparse_equal_scoring":
            probabilities[i] = [0.55, 0.53, 0.54, 0.52]
        if q == "Q4_K_M" and s == "G-strict" and scenario == "strict_reversal":
            probabilities[i] = reference[::-1]
    if args.h3_paired:
        if scenario == "paired_close_scoring":
            for template in ("T0", "T4"):
                probabilities[contexts.index(("Q4_K_M", template, "L"))] = [0.47, 0.49, 0.51, 0.53]
                probabilities[contexts.index(("Q4_K_M", template, "G-strict"))] = [
                    0.36, 0.361, 0.362, 0.363
                ]
        if scenario in {"paired_offsetting_reversals", "paired_strict_reversal"}:
            probabilities[contexts.index(("Q4_K_M", "T0", "G-strict"))] = reference[::-1] - 0.02
        if scenario == "paired_offsetting_reversals":
            probabilities[contexts.index(("Q4_K_M", "T4", "L"))] = [0.515, 0.505, 0.495, 0.485]
        if scenario == "paired_strict_reversal":
            probabilities[contexts.index(("Q4_K_M", "T4", "G-strict"))] = reference[::-1] - 0.02
        for q, t, s in contexts:
            if s == "G-lenient":
                probabilities[contexts.index((q, t, s))] = (
                    probabilities[contexts.index((q, t, "G-strict"))] + 0.04
                )
    truth = sum(
        np.sign(probabilities[i, left] - probabilities[i, right]) == 1
        for i in matched_strict
        for left in range(4)
        for right in range(left + 1, 4)
    ) / (len(matched_strict) * 6) - sum(
        np.sign(probabilities[i, left] - probabilities[i, right]) == 1
        for i in matched_l
        for left in range(4)
        for right in range(left + 1, 4)
    ) / (len(matched_l) * 6)
    results, population_tests = [], []
    for _ in range(args.trials):
        if args.h3_paired:
            # A strict-correct generation is always lenient-correct.
            item_difficulty = rng.random(args.items)
            shape = (len(contexts) // 3, len(reference), args.items)
            draws = np.where(rng.random(shape) < 0.65, item_difficulty, rng.random(shape))
            draws = np.repeat(draws, 3, axis=0)
            observations = draws < probabilities[..., None]
        else:
            observations = paired_binary(probabilities)
        trial = evaluate(observations, 0, replicates=args.replicates, seed=int(rng.integers(2**32)))
        contrast = ratio(*paired_rate(trial, matched_strict)) - ratio(
            *paired_rate(trial, matched_l)
        )
        estimate, draws = contrast[0], contrast[1:]
        results.append((estimate, centered_bootstrap_p(estimate, draws, 0.0), bounds(draws)[0]))
        if args.h3_paired:
            exact = population_scoring_reversal_p([(contexts, 0, trial)])
            population_tests.append((estimate, exact, bounds(draws)[0]))
    report(f"H3 {scenario}", truth, results, 0.0, 0.03 if args.h3_paired else None)
    if args.h3_paired:
        report(f"H3 {scenario} with simultaneous directions", truth, population_tests, 0.0, 0.03)
