from itertools import combinations

import numpy as np

FACTORS = ("model", "quant", "template", "scoring")


def orthogonal_effects(values):
    """Balanced factorial sums of squares, with one explicit term for every interaction."""
    y = np.asarray(values, dtype=float)
    if y.ndim < 4 or min(y.shape[-4:]) < 2:
        raise ValueError("Expected the trailing axes to be model, quant, template, scoring.")
    axes = tuple(range(y.ndim - 4, y.ndim))
    terms = {(): y.mean(axis=axes, keepdims=True)}
    sums = {}
    for size in range(1, 5):
        for subset in combinations(range(4), size):
            others = tuple(axis for i, axis in enumerate(axes) if i not in subset)
            effect = y.mean(axis=others, keepdims=True)
            for lower, term in terms.items():
                if set(lower).issubset(subset):
                    effect = effect - term
            terms[subset] = effect
            multiplier = np.prod([y.shape[axis] for axis in others], dtype=int)
            sums[tuple(FACTORS[i] for i in subset)] = (effect**2).sum(axis=axes) * multiplier
    remaining = sum(ss for term, ss in sums.items() if term != ("model",))
    relevant = sum(ss for term, ss in sums.items() if "model" in term and len(term) > 1)
    rrv = np.divide(relevant, remaining, out=np.full_like(remaining, np.nan), where=remaining > 0)
    return sums, rrv


def cross_item_variance(values, weights):
    """Correct projected squared effects for finite-sample item noise.

    The corrected quantities are averages of inner products between different
    item projections, so independent draws have the population squared effect
    as their expectation. A corrected component can be negative.
    """
    y = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if y.ndim != 5 or weights.ndim != 2 or weights.shape[1] != y.shape[0]:
        raise ValueError("Expected item × model × quant × template × scoring and aligned weights.")
    n = y.shape[0]
    if n < 2 or not np.allclose(weights.sum(axis=1), n):
        raise ValueError("Each bootstrap sample must contain n draws, and n must be at least two.")
    means = (weights @ y.reshape(n, -1) / n).reshape(-1, *y.shape[1:])
    fitted, _ = orthogonal_effects(means)
    item, _ = orthogonal_effects(y)
    adjusted = {
        term: (n * ss - weights @ (item[term] / n)) / (n - 1) for term, ss in fitted.items()
    }
    relevant = sum(ss for term, ss in adjusted.items() if "model" in term and len(term) > 1)
    remaining = sum(ss for term, ss in adjusted.items() if term != ("model",))
    return relevant, remaining


def studentized_variance_contrast(values, margin=0.05):
    """Estimate the contrast and U-statistic standard error for paired independent items."""
    y = np.asarray(values, dtype=float)
    if y.ndim != 5 or y.shape[0] < 4 or not 0 <= margin < 1:
        raise ValueError("Use at least four item vectors and a margin in [0, 1).")
    n, models = y.shape[:2]
    values = y.reshape(n, models, -1)
    condition = values.mean(axis=1, keepdims=True)
    neutral = condition - condition.mean(axis=2, keepdims=True)
    centered = values - condition
    interaction = (centered - centered.mean(axis=2, keepdims=True)).reshape(n, -1)
    neutral = neutral.reshape(n, -1)
    kernel = (1 - margin) * (interaction @ interaction.T) - (
        margin * models
    ) * (neutral @ neutral.T)
    np.fill_diagonal(kernel, 0)
    total = kernel.sum()
    squared = np.square(kernel).sum()
    row_squared = np.square(kernel.sum(axis=1)).sum()
    pairs = n * (n - 1)
    overlap = (row_squared - squared) / (pairs * (n - 2))
    disjoint = (total**2 - 4 * row_squared + 2 * squared) / (pairs * (n - 2) * (n - 3))
    variance = (4 * (n - 2) * (overlap - disjoint) + 2 * (squared / pairs - disjoint)) / pairs
    return float(total / pairs), float(np.sqrt(variance)) if variance > 0 else np.nan
