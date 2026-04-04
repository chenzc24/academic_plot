"""Tests for academic_plot.distribution module."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from academic_plot.distribution import box_plot, violin_plot, histogram_plot


class TestBoxPlot:
    def test_returns_figure(self):
        groups = [np.random.normal(0, 1, 30), np.random.normal(2, 1, 30)]
        fig = box_plot(groups, ["A", "B"])
        assert isinstance(fig, plt.Figure)

    def test_ylabel(self):
        groups = [np.array([1, 2, 3])]
        fig = box_plot(groups, ["X"], ylabel="Score")
        ax = fig.axes[0]
        assert ax.get_ylabel() == "Score"


class TestViolinPlot:
    def test_returns_figure(self):
        groups = [np.random.normal(0, 1, 30), np.random.normal(2, 1, 30)]
        fig = violin_plot(groups, ["A", "B"])
        assert isinstance(fig, plt.Figure)


class TestHistogramPlot:
    def test_returns_figure(self):
        data = np.random.normal(0, 1, 100)
        fig = histogram_plot(data)
        assert isinstance(fig, plt.Figure)

    def test_with_kde(self):
        data = np.random.normal(0, 1, 100)
        fig = histogram_plot(data, show_kde=True)
        assert isinstance(fig, plt.Figure)
