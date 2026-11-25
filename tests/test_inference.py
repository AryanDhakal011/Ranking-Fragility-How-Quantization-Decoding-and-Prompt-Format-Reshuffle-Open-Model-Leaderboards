import numpy as np
import pytest

from rankfrag.analysis.decompose import cross_item_variance, studentized_variance_contrast
from rankfrag.analysis.inference import format_trends, holm, partial_conjunction
from rankfrag.analysis.metrics import evaluate
from rankfrag.analysis.summary import (
    global_reversal_p,
    pooled_rates,
    population_scoring_reversal_p,
    split_half,
)


def test_holm_preserves_family_size_for_missing_test():
    adjusted = holm({"H1": 0.01, "H2": 0.04, "H3": 0.03, "H4": np.nan})
    assert adjusted["H1"] == pytest.approx(0.04)
    assert adjusted["H2"] == pytest.approx(0.09)
    assert adjusted["H3"] == pytest.approx(0.09)
    assert np.isnan(adjusted["H4"])


def test_partial_conjunction_requires_two_signals():
    assert partial_conjunction([0.001, 0.03, 0.45], 2) == pytest.approx(0.06)
    assert np.isnan(partial_conjunction([0.001, np.nan], 2))


def test_aggregate_recovers_planted_headline_reversal():
    high = np.r_[np.ones(50), np.zeros(10)]
    low = np.r_[np.ones(10), np.zeros(50)]
    ref = ("F16", "T0", "L")
    headline = ("Q4_K_M", "T4", "G-lenient")
    grid = [[high, low], [low, high]]
    trial = [([ref, headline], 0, evaluate(grid, 0, replicates=100))]
    result = {row["scope"]: row for row in pooled_rates(trial)}
    assert result["headline"]["numerator"] == 1
    assert result["headline"]["denominator"] == 1
    assert result["headline"]["value"] == 1
    assert global_reversal_p(trial) < 0.001


def test_format_trend_uses_a_shared_template():
    rows = [
        ("mmlu", "a", "F16", "T0", 100, 1),
        ("mmlu", "a", "Q4_K_M", "T0", 100, 21),
        ("mmlu", "a", "Q3_K_M", "T0", 100, 41),
        ("mmlu", "a", "F16", "T1", 100, 100),
    ]
    assert format_trends(rows)[0]["rho"] == pytest.approx(1)


@pytest.mark.parametrize("unknown", [None, "reference", "strict", "constrained"])
def test_scoring_population_bound_requires_each_direction(unknown):
    ref = ("F16", "T0", "L")
    strict = ("Q4_K_M", "T4", "G-strict")
    constrained = ("Q4_K_M", "T4", "L")
    wins = np.array([[[50], [10], [50]]])
    losses = 60 - wins
    if unknown is not None:
        idx = ("reference", "strict", "constrained").index(unknown)
        wins[0, idx, 0] = losses[0, idx, 0] = 30
    trial = ([ref, strict, constrained], 0, {"wins": wins, "losses": losses})
    p = population_scoring_reversal_p([trial])
    assert p < 0.001 if unknown is None else p == 1


def test_split_half_excess_uses_matched_half_sample_noise():
    ref = np.array([[1, 1, 1, 1], [0, 0, 0, 0]])
    grid = np.array([ref, ref, ref[::-1]])
    noise, excess = split_half(grid, 0, seed=1, repetitions=20)
    assert np.all(excess[:, :2] == 0)
    assert np.all(noise == 0)
    assert np.all(excess[:, 2] == 1)


def test_studentized_contrast_matches_cross_item_point_estimate():
    rng = np.random.default_rng(204)
    items = rng.integers(0, 2, size=(24, 5, 4, 4, 3))
    for margin in (0.0, 0.05, 0.20):
        relevant, remaining = cross_item_variance(items, np.ones((1, len(items))))
        estimate, _error = studentized_variance_contrast(items, margin=margin)
        assert estimate == pytest.approx((relevant - margin * remaining)[0])
