"""Regression tests for exact rank-based permutation tests."""

import pytest
from scipy.stats import spearmanr

from evaluation.ffr.spearman import exact_spearman


def test_exact_spearman_seven_conditions():
    result = exact_spearman([1, 2, 3, 4, 5, 6, 7], [6, 7, 5, 4, 3, 2, 1])
    assert result["rho"] == pytest.approx(-27 / 28)
    assert result["n_permutations"] == 5040
    assert result["n_extreme"] == 14
    assert result["p_value"] == pytest.approx(14 / 5040)


def test_exact_spearman_tied_ranks():
    x, y = [1, 2, 3], [2, 2, 1]
    result = exact_spearman(x, y)
    assert result["rho"] == pytest.approx(spearmanr(x, y).statistic)
    assert result["n_permutations"] == 6
    assert result["n_extreme"] == 4
    assert result["p_value"] == pytest.approx(4 / 6)


def test_exact_spearman_constant_ranks():
    with pytest.raises(ValueError, match="constant ranks"):
        exact_spearman([1, 2, 3], [1, 1, 1])
