"""Tests for academic_plot.nonlinear module."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from academic_plot.nonlinear import (
    MODELS,
    exp_fit_plot,
    log_fit_plot,
    multi_fit_plot,
    poly_fit_plot,
    power_fit_plot,
    sigmoid_fit_plot,
)
from academic_plot.utils import generate_sample_nonlinear


class TestModelsRegistry:
    def test_all_models_present(self):
        expected = {"poly2", "exp", "log", "sigmoid", "power"}
        assert set(MODELS.keys()) == expected

    def test_each_model_is_callable(self):
        for name, (fn, kw) in MODELS.items():
            assert callable(fn)


class TestPolyFitPlot:
    def test_returns_figure(self):
        x, y = generate_sample_nonlinear("exp", n=30)
        fig = poly_fit_plot(x, y)
        assert isinstance(fig, plt.Figure)


class TestExpFitPlot:
    def test_returns_figure(self):
        x, y = generate_sample_nonlinear("exp")
        fig = exp_fit_plot(x, y)
        assert isinstance(fig, plt.Figure)


class TestLogFitPlot:
    def test_returns_figure(self):
        x, y = generate_sample_nonlinear("log")
        fig = log_fit_plot(x, y)
        assert isinstance(fig, plt.Figure)


class TestSigmoidFitPlot:
    def test_returns_figure(self):
        x, y = generate_sample_nonlinear("sigmoid")
        fig = sigmoid_fit_plot(x, y)
        assert isinstance(fig, plt.Figure)


class TestPowerFitPlot:
    def test_returns_figure(self):
        x, y = generate_sample_nonlinear("power")
        fig = power_fit_plot(x, y)
        assert isinstance(fig, plt.Figure)


class TestMultiFitPlot:
    def test_returns_figure(self):
        x, y = generate_sample_nonlinear("exp")
        fig = multi_fit_plot(x, y, models=["poly2", "exp"])
        assert isinstance(fig, plt.Figure)

    def test_labels(self):
        x, y = generate_sample_nonlinear("exp")
        fig = multi_fit_plot(x, y, xlabel="X", ylabel="Y", title="Test")
        ax = fig.axes[0]
        assert ax.get_xlabel() == "X"
        assert ax.get_ylabel() == "Y"
        assert ax.get_title() == "Test"
