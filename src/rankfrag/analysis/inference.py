import math

import numpy as np
from scipy.stats import spearmanr

BIT_ORDER = ("F16", "Q8_0", "Q5_K_M", "Q4_K_M", "Q3_K_M")


def holm(p_values):
    """Adjust an entire family, retaining unavailable tests as p=1 for multiplicity."""
    ordered = sorted(
        (value if np.isfinite(value) else 1.0, name) for name, value in p_values.items()
    )
    upper = 0.0
    adjusted = {}
    for index, (p, name) in enumerate(ordered):
        if not 0 <= p <= 1:
            raise ValueError("Invalid p-value")
        upper = min(1.0, max(upper, (len(ordered) - index) * p))
        adjusted[name] = upper if np.isfinite(p_values[name]) else np.nan
    return adjusted


def centered_bootstrap_p(estimate, replicates, null):
    """Candidate one-sided bootstrap test, subject to pre-freeze null validation."""
    replicate = np.asarray(replicates, dtype=float)
    replicate = replicate[np.isfinite(replicate)]
    if not math.isfinite(estimate) or len(replicate) < 100:
        return np.nan
    return (1 + np.count_nonzero(replicate - estimate >= estimate - null)) / (1 + len(replicate))


def partial_conjunction(p_values, minimum):
    p_values = np.asarray(p_values, dtype=float)
    if len(p_values) < minimum or np.isfinite(p_values).sum() < minimum:
        return np.nan
    ordered = np.sort(np.where(np.isfinite(p_values), p_values, 1.0))
    return min(1.0, (len(ordered) - minimum + 1) * ordered[minimum - 1])


def format_trends(formats):
    """Compare strict rejection rates using the same MC benchmark/template mix per quant."""
    observed = {}
    for benchmark, model, quant, template, n, invalid, *_rest in formats:
        if benchmark == "gsm8k":
            continue
        observed.setdefault(model, {}).setdefault(quant, {})[benchmark, template] = (n, invalid)
    rows = []
    for model, quants in observed.items():
        levels = [q for q in BIT_ORDER if q in quants]
        shared = set.intersection(*(set(quants[q]) for q in levels))
        rates = []
        for quant in levels:
            items = [quants[quant][cell] for cell in sorted(shared)]
            n, invalid = map(sum, zip(*items, strict=True)) if items else (0, 0)
            rates.append(invalid / n if n else np.nan)
        rho = np.nan
        if len(levels) >= 3 and shared and max(rates) > min(rates):
            rho = spearmanr(range(len(levels)), rates).statistic
        rows.append(
            {
                "model": model,
                "rho": rho,
                "quant_levels": len(levels),
                "matched_templates_benchmarks": len(shared),
            }
        )
    return rows
