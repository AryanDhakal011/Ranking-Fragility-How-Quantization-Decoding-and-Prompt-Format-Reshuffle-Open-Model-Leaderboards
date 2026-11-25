import numpy as np
from scipy.stats import binom

from .metrics import bounds

HEADLINE = ("Q4_K_M", "T4", "G-lenient")


def paired_rate(results, indexes):
    numerator = results["numerator"][:, indexes].sum(axis=1)
    denominator = results["denominator"][:, indexes].sum(axis=1)
    return numerator, denominator


def ratio(numerator, denominator):
    return np.divide(
        numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0
    )


def pooled_rates(benchmarks):
    rows = []
    for label in ("pooled", "headline", "L", "G-strict", "G-lenient"):
        counts = []
        for contexts, reference, results in benchmarks:
            choices = {
                "pooled": [i for i in range(len(contexts)) if i != reference],
                "headline": [i for i, context in enumerate(contexts) if context == HEADLINE],
                **{
                    scoring: [
                        i
                        for i, (q, t, s) in enumerate(contexts)
                        if s == scoring and (q, t) != contexts[reference][:2]
                    ]
                    for scoring in ("L", "G-strict", "G-lenient")
                },
            }
            counts.append(paired_rate(results, choices[label]))
        numerator, denominator = np.sum(counts, axis=0)
        rates = ratio(numerator, denominator)
        rows.append(
            {
                "scope": label,
                "numerator": numerator[0],
                "denominator": denominator[0],
                "value": rates[0],
                "ci_lo": bounds(rates[1:])[0],
                "ci_hi": bounds(rates[1:])[1],
                "valid_replicates": np.isfinite(rates[1:]).sum(),
                "distribution": rates,
            }
        )
    return rows


def global_reversal_p(benchmarks):
    """Conservative existence test across prespecified models, directions, and contexts."""
    values = []
    for contexts, reference, results in benchmarks:
        wins, losses = (results[name][0] for name in ("wins", "losses"))
        direct = binom.sf(wins - 1, wins + losses, 0.5)
        reverse = binom.sf(losses - 1, wins + losses, 0.5)
        deployed = np.arange(len(contexts)) != reference
        values.extend(
            [
                np.maximum(direct[reference], reverse[deployed]).ravel(),
                np.maximum(reverse[reference], direct[deployed]).ravel(),
            ]
        )
    family = np.concatenate(values)
    return min(1.0, float(family.min()) * len(family))


def population_scoring_reversal_p(benchmarks):
    """Bound the matched strict-minus-constrained reversal contrast using paired sign tests."""
    tests = []
    for contexts, reference, results in benchmarks:
        settings = {
            scoring: {(q, t): i for i, (q, t, s) in enumerate(contexts) if s == scoring}
            for scoring in ("G-strict", "L")
        }
        matched = sorted(
            (settings["G-strict"].keys() & settings["L"].keys()) - {contexts[reference][:2]}
        )
        if not matched:
            continue
        selected = [
            reference,
            *(settings["G-strict"][context] for context in matched),
            *(settings["L"][context] for context in matched),
        ]
        wins, losses = (results[field][0, selected] for field in ("wins", "losses"))
        total = wins + losses
        positive = binom.sf(wins - 1, total, 0.5)
        negative = binom.sf(losses - 1, total, 0.5)
        tests.append((positive, negative, len(matched)))
    if not tests:
        return np.nan

    family_size = 2 * sum(positive.size for positive, _, _ in tests)
    thresholds = np.unique(
        np.r_[
            1.0,
            *(np.minimum(1.0, p.ravel() * family_size) for test in tests for p in test[:2]),
        ]
    )

    def lower_numerator(alpha):
        lower = 0
        for positive, negative, n in tests:
            # Zero denotes an unresolved direction. Count every feasible L reversal
            # against the contrast and count only guaranteed strict reversals for it.
            signs = (positive * family_size <= alpha).astype(int) - (
                negative * family_size <= alpha
            ).astype(int)
            reference, strict, constrained = signs[0], signs[1 : n + 1], signs[n + 1 :]
            ref_positive = (strict == -1).sum(axis=0) - (constrained != 1).sum(axis=0)
            ref_negative = (strict == 1).sum(axis=0) - (constrained != -1).sum(axis=0)
            unresolved = np.minimum(0, np.minimum(ref_positive, ref_negative))
            lower += np.where(
                reference > 0, ref_positive, np.where(reference < 0, ref_negative, unresolved)
            ).sum()
        return lower

    left, right = 0, len(thresholds) - 1
    while left < right:
        middle = (left + right) // 2
        if lower_numerator(thresholds[middle]) > 0:
            right = middle
        else:
            left = middle + 1
    return float(thresholds[left])


def split_half(correctness, reference, *, seed, repetitions=1000):
    """Compare reference-to-deployment flips and noise at matched half-sample sizes."""
    _, models, n = correctness.shape
    left, right = np.triu_indices(models, k=1)
    delta = correctness[:, left] - correctness[:, right]
    rng = np.random.default_rng(seed)
    noise = np.empty(repetitions)
    excess = np.empty((repetitions, len(correctness)))
    for index in range(repetitions):
        first, second = np.array_split(rng.permutation(n), 2)
        one = np.sign(delta[:, :, first].sum(axis=-1))
        two = np.sign(delta[:, :, second].sum(axis=-1))
        noise[index] = np.mean(one[reference] * two[reference] == -1)
        forward = np.mean(one[reference] * two == -1, axis=-1)
        backward = np.mean(two[reference] * one == -1, axis=-1)
        excess[index] = (forward + backward) / 2 - noise[index]
    return noise, excess
