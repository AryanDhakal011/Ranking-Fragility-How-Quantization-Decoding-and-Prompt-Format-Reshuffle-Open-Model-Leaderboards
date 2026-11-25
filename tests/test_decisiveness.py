import runpy

import numpy as np

from rankfrag.analysis.metrics import bootstrap_sign_table, posterior_weighted_reversals


def test_relaxing_interval_keeps_decisive_pairs():
    strict = bootstrap_sign_table(40)
    relaxed = bootstrap_sign_table(40, 0.90)
    assert np.all(relaxed[strict != 0] == strict[strict != 0])
    assert np.count_nonzero(relaxed) > np.count_nonzero(strict)


def test_feasibility_preserves_aligned_identical_model_outcomes():
    simulate = runpy.run_path("scripts/simulate_decisiveness.py")["simulate"]
    pilot = np.tile(np.array([0, 1, 0, 1], dtype=np.int8), (2, 5, 1))
    for result in simulate(pilot, 30, 50, 20261126):
        assert result["expected_decisive_pairs"] == 0
        assert result["undefined_rate"] == 1
        assert result["expected_dprr_given_defined"] is None


def test_scoring_stress_uses_declared_population_contrasts_and_nested_parsers():
    harness = runpy.run_path("scripts/simulate_scoring_v11.py")
    scenarios = {"paired_null": 0, "offsetting": 0, "sesoi": 14 / 450, "double_sesoi": 0.06}
    for scenario, expected in scenarios.items():
        probabilities = harness["populations"](scenario)
        assert harness["population_contrast"](probabilities) == expected
        y = harness["simulated_items"](probabilities[0], 60, np.random.default_rng(123))
        assert y.shape == (48, 5, 60)
        assert np.all(y[1::3] <= y[2::3])


def test_reversal_stress_has_declared_population_rates(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    harness = runpy.run_path("scripts/simulate_reversal_v11.py")
    for scenario, count in (("boundary", 0), ("sesoi", 72), ("double_sesoi", 141)):
        p = harness["populations"](scenario)
        assert harness["population_dprr"](p) == count / 1410


def test_prediction_stress_preserves_the_three_benchmark_pair_panel():
    harness = runpy.run_path("scripts/simulate_prediction_v11.py")
    shuffled = harness["generate"](20261133, 0.7, True)
    panel = {(row["benchmark"], row["pair"]) for row in shuffled}
    assert len(panel) == 30
    assert len(shuffled) == 30 * 45


def test_weighted_reversals_exclude_unordered_reference_pairs():
    wins = np.array([[[2, 10, 1], [0, 0, 3]]])
    losses = np.array([[[2, 0, 2], [4, 11, 1]]])
    result = posterior_weighted_reversals(wins, losses, 0)
    assert result.tolist() == [[0.0, 1.0]]


def test_bca_delete_one_agrees_with_full_recomputation(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    harness = runpy.run_path("scripts/simulate_bca_v12.py")
    generated = runpy.run_path("scripts/simulate_scoring_v11.py")
    y = generated["simulated_items"](
        generated["populations"]("offsetting")[0], 24, np.random.default_rng(202)
    )
    before = harness["evaluate"](y, 0, replicates=1)
    deletion = harness["delete_one"](y, before)
    for index in (0, 7, 16):
        after = harness["evaluate"](np.delete(y, index, axis=-1), 0, replicates=1)
        numerator, denominator = harness["reversal_counts"](after["pair_direction"][:1])
        assert (deletion[0][index], deletion[1][index]) == (numerator[0], denominator[0])
