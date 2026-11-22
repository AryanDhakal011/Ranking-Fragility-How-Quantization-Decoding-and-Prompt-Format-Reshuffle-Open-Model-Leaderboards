from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.stats import binom, kendalltau, rankdata


@lru_cache(maxsize=8)
def bootstrap_sign_table(n):
    """Direction of the exact paired percentile bootstrap interval for each count pair."""
    table = np.zeros((n + 1, n + 1), dtype=np.int8)
    discordant = np.arange(n + 1)
    for total in range(1, n + 1):
        wins = np.arange(total // 2 + 1, total + 1)
        lose = total - wins
        weights = binom.pmf(discordant, n, total / n)
        tails = binom.cdf(discordant[None, :] // 2, discordant[None, :], wins[:, None] / total)
        decisive = np.sum(tails * weights, axis=1) < 0.025
        table[wins[decisive], lose[decisive]] = 1
        table[lose[decisive], wins[decisive]] = -1
    return table


def evaluate(correctness, reference, *, replicates=2000, seed=20261122):
    """Compute paired measures for a complete context × model × item binary tensor."""
    y = np.asarray(correctness, dtype=np.int16)
    if y.ndim != 3 or y.shape[1] < 2 or not y.shape[2] or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected a binary context × model × item tensor.")
    _contexts, models, n = y.shape
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=replicates)
    weights = np.vstack([np.ones(n, dtype=int), counts]).astype(np.float64)
    scores = np.einsum("ri,cmi->rcm", weights, y, optimize=True) / n
    i, j = np.array(list(combinations(range(models), 2))).T
    delta = y[:, i] - y[:, j]
    wins = np.einsum("ri,cpi->rcp", weights, delta > 0, optimize=True).astype(int)
    losses = np.einsum("ri,cpi->rcp", weights, delta < 0, optimize=True).astype(int)
    decisive = bootstrap_sign_table(n)[wins, losses]
    reference_direction = decisive[:, reference : reference + 1]
    reversals = (decisive * reference_direction == -1).sum(axis=-1)
    denominator = np.broadcast_to((reference_direction != 0).sum(axis=-1), reversals.shape)
    flips = (
        np.sign(wins - losses)
        * np.sign(wins[:, reference : reference + 1] - losses[:, reference : reference + 1])
        == -1
    ).mean(axis=-1)
    dprr = np.divide(
        reversals, denominator, out=np.full(reversals.shape, np.nan), where=denominator > 0
    )
    ref_top = scores[:, reference, :].argmax(axis=-1)
    selected = np.take_along_axis(scores, ref_top[:, None, None], axis=-1)[..., 0]
    best = scores.max(axis=-1)
    # Kendall tau-b from all pair signs. A zero denominator signals a constant ranking.
    signs = np.sign(wins - losses)
    ref_signs = signs[:, reference : reference + 1]
    tau_denominator = np.sqrt((signs != 0).sum(axis=-1) * (ref_signs != 0).sum(axis=-1))
    tau = np.divide(
        (signs * ref_signs).sum(axis=-1),
        tau_denominator,
        out=np.full(tau_denominator.shape, np.nan),
        where=tau_denominator > 0,
    )
    return {
        "accuracy": scores,
        "dprr": dprr,
        "numerator": reversals,
        "denominator": denominator,
        "any_flip": flips,
        "tau": tau,
        "regret": best - selected,
        "top1": (best == selected),
        "pair_direction": decisive,
        "wins": wins,
        "losses": losses,
        "bootstrap_weights": weights,
    }


def bounds(values):
    valid = np.asarray(values)
    valid = valid[np.isfinite(valid)]
    if not len(valid):
        return np.nan, np.nan
    return np.quantile(valid, [0.025, 0.975])


def budget_curve(accuracy, quantization, *, repeats=1000, seed=20261122):
    rng = np.random.default_rng(seed)
    consensus = rankdata(accuracy.mean(axis=0), method="average")
    groups = [np.where(np.array(quantization) == q)[0] for q in sorted(set(quantization))]
    data = {"random": [], "stratified": []}
    for size in range(1, len(accuracy) + 1):
        values = {strategy: [] for strategy in data}
        for _ in range(repeats):
            random = rng.permutation(len(accuracy))
            first = rng.permutation([rng.choice(group) for group in groups])
            ordered = np.r_[first, random[~np.isin(random, first)]]
            for strategy, indexes in (("random", random), ("stratified", ordered)):
                rank = rankdata(accuracy[indexes[:size]].mean(axis=0), method="average")
                tau = kendalltau(rank, consensus).statistic
                if np.isfinite(tau):
                    values[strategy].append(tau)
        for strategy, taus in values.items():
            percentiles = np.quantile(taus, [0.1, 0.5, 0.9]) if taus else [np.nan] * 3
            data[strategy].append((size, *percentiles, len(taus)))
    return data
