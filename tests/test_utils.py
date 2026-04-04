"""Tests for academic_plot.utils module."""

import numpy as np
import pytest

from academic_plot.utils import (
    generate_sample_linear,
    generate_sample_nonlinear,
    r2_score,
)


class TestR2Score:
    def test_perfect_fit(self):
        y = np.array([1.0, 2.0, 3.0])
        assert r2_score(y, y) == pytest.approx(1.0)

    def test_near_perfect(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 2.0, 2.9])
        assert 0.98 < r2_score(y_true, y_pred) < 1.0

    def test_constant_prediction(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.full(3, np.mean(y_true))
        assert r2_score(y_true, y_pred) == pytest.approx(0.0, abs=1e-10)

    def test_worse_than_mean(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([10.0, 20.0, 30.0])
        assert r2_score(y_true, y_pred) < 0.0


class TestGenerateSampleLinear:
    def test_shape(self):
        x, y = generate_sample_linear(n=50)
        assert x.shape == (50,)
        assert y.shape == (50,)

    def test_reproducible(self):
        a1 = generate_sample_linear(seed=42)
        a2 = generate_sample_linear(seed=42)
        np.testing.assert_array_equal(a1[0], a2[0])
        np.testing.assert_array_equal(a1[1], a2[1])

    def test_sorted_by_x(self):
        x, _ = generate_sample_linear()
        assert np.all(np.diff(x) >= 0)


class TestGenerateSampleNonlinear:
    @pytest.mark.parametrize("kind", ["exp", "log", "sigmoid", "power"])
    def test_shape(self, kind):
        x, y = generate_sample_nonlinear(kind=kind, n=40)
        assert x.shape == (40,)
        assert y.shape == (40,)

    def test_unknown_kind_raises(self):
        with pytest.raises(ValueError, match="Unknown kind"):
            generate_sample_nonlinear(kind="invalid")

    def test_reproducible(self):
        a1 = generate_sample_nonlinear("exp", seed=42)
        a2 = generate_sample_nonlinear("exp", seed=42)
        np.testing.assert_array_equal(a1[0], a2[0])
        np.testing.assert_array_equal(a1[1], a2[1])
