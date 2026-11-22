import numpy as np
import pytest

from rankfrag.analysis.decompose import orthogonal_effects
from rankfrag.analysis.metrics import bootstrap_sign_table, evaluate


def test_planted_reversal_and_nonreversal():
    top = [1] * 70 + [0] * 30
    middle = [1] * 35 + [0] * 65
    bottom = [1] * 10 + [0] * 90
    results = evaluate([[top, middle, bottom], [middle, top, bottom]], 0, replicates=100)
    assert results["denominator"][0, 1] == 3
    assert results["numerator"][0, 1] == 1
    assert results["dprr"][0, 1] == pytest.approx(1 / 3)
    assert results["regret"][0, 1] == pytest.approx(0.35)
    assert results["tau"][0, 1] == pytest.approx(1 / 3)


def test_no_decisive_pairs_yields_missing_rate():
    y = np.ones((2, 2, 12))
    results = evaluate(y, 0, replicates=20)
    assert np.isnan(results["dprr"]).all()
    assert np.isnan(results["tau"]).all()
    assert not results["regret"].any()


def test_exact_inner_bootstrap_matches_exhaustive_small_case():
    from collections import Counter
    from itertools import product

    n = 5
    table = bootstrap_sign_table(n)
    for wins in range(n + 1):
        for losses in range(n + 1 - wins):
            delta = [1] * wins + [-1] * losses + [0] * (n - wins - losses)
            outcomes = Counter(sum(draw) for draw in product(delta, repeat=n))
            positive = sum(count for score, count in outcomes.items() if score <= 0) / n**n
            negative = sum(count for score, count in outcomes.items() if score >= 0) / n**n
            assert table[wins, losses] == int(positive < 0.025) - int(negative < 0.025)


def test_planted_variance_share_includes_highest_interaction():
    m, q, t, s = np.ix_(*([np.array([-1, 1])] * 4))
    y = 3 * m + 2 * q + m * t + m * q * t * s
    terms, rrv = orthogonal_effects(y)
    assert terms[("model",)] == 16 * 9
    assert terms[("model", "quant", "template", "scoring")] == 16
    assert sum(terms.values()) == pytest.approx(((y - y.mean()) ** 2).sum())
    assert rrv == pytest.approx(1 / 3)
