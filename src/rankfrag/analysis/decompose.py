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
