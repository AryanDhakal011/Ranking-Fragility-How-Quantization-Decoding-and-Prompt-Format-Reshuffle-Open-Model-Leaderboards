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


def split_half(correctness, *, seed, repetitions=1000):
    models, n = correctness.shape
    left, right = np.triu_indices(models, k=1)
    delta = correctness[left] - correctness[right]
    rng = np.random.default_rng(seed)
    rates = []
    for _ in range(repetitions):
        first, second = np.array_split(rng.permutation(n), 2)
        one = np.sign(delta[:, first].sum(axis=1))
        two = np.sign(delta[:, second].sum(axis=1))
        rates.append(np.mean(one * two == -1))
    return rates
