import numpy as np

from .metrics import evaluate
from .summary import paired_rate, ratio

METHODS = ("L", "G-strict", "G-lenient")
RANK_METRICS = ("dprr", "weighted_reversal", "tau", "regret", "top1", "any_flip")


def scoring_estimates(correctness, contexts, *, replicates, seed, common=None):
    """Compare the same deployed settings for each scoring arm and reference policy."""
    by_method = {
        method: {(q, t): index for index, (q, t, s) in enumerate(contexts) if s == method}
        for method in METHODS
    }
    canonical = ("F16", "T0")
    settings = sorted(
        set.intersection(*(set(indices) for indices in by_method.values())) - {canonical}
    )
    if not settings:
        raise ValueError("Scoring comparisons require at least one matched deployed setting.")
    common_index = by_method["L"][canonical]
    if common is None:
        common = evaluate(correctness, common_index, replicates=replicates, seed=seed)
    results = {}
    for method, indices in by_method.items():
        deployed = [indices[setting] for setting in settings]
        matched = evaluate(
            correctness[[indices[canonical], *deployed]], 0, replicates=replicates, seed=seed
        )
        for policy, result, indexes in (
            ("leaderboard_practice", common, deployed),
            ("matched_reference", matched, list(range(1, len(deployed) + 1))),
        ):
            draws = {
                metric: np.mean(result[metric][:, indexes], axis=1)
                for metric in RANK_METRICS
                if metric != "dprr"
            }
            numerator, denominator = paired_rate(result, indexes)
            draws["dprr"] = ratio(numerator, denominator)
            draws["numerator"] = numerator
            draws["denominator"] = denominator
            results[policy, method] = draws
    return results
