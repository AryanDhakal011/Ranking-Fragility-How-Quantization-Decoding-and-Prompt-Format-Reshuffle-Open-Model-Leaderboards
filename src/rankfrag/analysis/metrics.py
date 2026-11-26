from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.special import betaincc
from scipy.stats import binom


@lru_cache(maxsize=8)
def bootstrap_sign_table(n, interval=0.95):
    """Direction of the exact paired percentile bootstrap interval for each count pair."""
    tail = round((1 - interval) / 2, 12)
    table = np.zeros((n + 1, n + 1), dtype=np.int8)
    discordant = np.arange(n + 1)
    for total in range(1, n + 1):
        wins = np.arange(total // 2 + 1, total + 1)
        lose = total - wins
        weights = binom.pmf(discordant, n, total / n)
        tails = binom.cdf(discordant[None, :] // 2, discordant[None, :], wins[:, None] / total)
        decisive = np.sum(tails * weights, axis=1) < tail
        table[wins[decisive], lose[decisive]] = 1
        table[lose[decisive], wins[decisive]] = -1
    return table


def evaluate(
    correctness, reference, *, replicates=2000, seed=20261122, interval=0.95, item_counts=None
):
    """Compute paired measures for a complete context × model × item binary tensor."""
    y = np.asarray(correctness, dtype=np.int16)
    if y.ndim != 3 or y.shape[1] < 2 or not y.shape[2] or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected a binary context × model × item tensor.")
    _contexts, models, support_size = y.shape
    observed = np.ones(support_size, dtype=int) if item_counts is None else np.asarray(item_counts)
    if observed.shape != (support_size,) or not np.issubdtype(observed.dtype, np.integer):
        raise ValueError("Item counts must be aligned integers.")
    n = int(observed.sum())
    if n < 1 or (observed < 0).any():
        raise ValueError("Item counts must be nonnegative with a positive total.")
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, observed / n, size=replicates)
    weights = np.vstack([observed, counts]).astype(np.float64)
    scores = np.einsum("ri,cmi->rcm", weights, y, optimize=True) / n
    i, j = np.array(list(combinations(range(models), 2))).T
    delta = y[:, i] - y[:, j]
    wins = np.einsum("ri,cpi->rcp", weights, delta > 0, optimize=True).astype(int)
    losses = np.einsum("ri,cpi->rcp", weights, delta < 0, optimize=True).astype(int)
    decisive = bootstrap_sign_table(n, interval)[wins, losses]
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
    weighted = posterior_weighted_reversals(wins, losses, reference, n=n)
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
        "weighted_reversal": weighted,
        "tau": tau,
        "regret": best - selected,
        "top1": (best == selected),
        "pair_direction": decisive,
        "wins": wins,
        "losses": losses,
        "bootstrap_weights": weights,
    }


@lru_cache(maxsize=8)
def posterior_sign_table(n):
    counts = np.arange(n + 1, dtype=float) + 0.5
    return betaincc(np.maximum.outer(counts, counts), np.minimum.outer(counts, counts), 0.5)


def posterior_weighted_reversals(wins, losses, reference, *, n=None):
    """Weight reversals of the observed reference order by its posterior sign probability."""
    ref_wins = wins[:, reference : reference + 1]
    ref_losses = losses[:, reference : reference + 1]
    direction = np.sign(ref_wins - ref_losses)
    deployed = np.sign(wins - losses)
    # Jeffreys prior on the conditional odds among discordant reference items.
    if n is None:
        n = int((ref_wins + ref_losses).max())
    confidence = posterior_sign_table(n)[ref_wins, ref_losses]
    # A tied reference has no chosen order and contributes no weight.
    weights = np.where(direction != 0, confidence, 0.0)
    numerator = (weights * (direction * deployed == -1)).sum(axis=-1)
    denominator = weights.sum(axis=-1)
    return np.divide(
        numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0
    )


def bounds(values):
    valid = np.asarray(values, dtype=float)
    valid = valid[np.isfinite(valid)]
    if not len(valid):
        return np.nan, np.nan
    return np.quantile(valid, [0.025, 0.975])


def budget_curve(correct_counts, quantization, *, repeats=1000, seed=20261122):
    """Estimate agreement along random nested context prefixes."""
    counts = np.asarray(correct_counts, dtype=np.int64)
    if counts.ndim != 2 or len(counts) != len(quantization) or not len(counts):
        raise ValueError(
            "Expected context × model correct counts with aligned quantization levels."
        )
    rng = np.random.default_rng(seed)
    levels = np.asarray(quantization)
    groups = [np.flatnonzero(levels == q) for q in sorted(set(quantization))]
    random_orders, stratified_orders = [], []
    for _ in range(repeats):
        order = rng.permutation(len(counts))
        first = rng.permutation([rng.choice(group) for group in groups])
        random_orders.append(order)
        stratified_orders.append(np.r_[first, order[~np.isin(order, first)]])

    i, j = np.triu_indices(counts.shape[-1], k=1)
    consensus = np.sign(counts[:, i].sum(axis=0) - counts[:, j].sum(axis=0))
    data = {}
    for strategy, orders in (("random", random_orders), ("stratified", stratified_orders)):
        prefixes = np.cumsum(counts[np.asarray(orders)], axis=1)
        signs = np.sign(prefixes[..., i] - prefixes[..., j])
        denominator = np.sqrt(np.count_nonzero(consensus) * np.count_nonzero(signs, axis=-1))
        tau = np.divide(
            (signs * consensus).sum(axis=-1),
            denominator,
            out=np.full(denominator.shape, np.nan),
            where=denominator > 0,
        )
        values = []
        for size, agreements in enumerate(tau.T, 1):
            valid = agreements[np.isfinite(agreements)]
            quantiles = np.quantile(valid, [0.1, 0.5, 0.9]) if len(valid) else [np.nan] * 3
            values.append((size, *quantiles, len(valid)))
        data[strategy] = values
    return data
