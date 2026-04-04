"""Tests for academic_plot.bar module."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from academic_plot.bar import bar_plot, grouped_bar_plot, stacked_bar_plot


class TestBarPlot:
    def test_returns_figure(self):
        fig = bar_plot(np.array([85, 92, 78]), ["A", "B", "C"])
        assert isinstance(fig, plt.Figure)

    def test_labels(self):
        fig = bar_plot(np.array([1, 2]), ["X", "Y"], ylabel="Score")
        ax = fig.axes[0]
        assert ax.get_ylabel() == "Score"


class TestGroupedBarPlot:
    def test_returns_figure(self):
        data = [
            {"values": np.array([1, 2, 3])},
            {"values": np.array([4, 5, 6])},
        ]
        fig = grouped_bar_plot(data, ["A", "B", "C"])
        assert isinstance(fig, plt.Figure)


class TestStackedBarPlot:
    def test_returns_figure(self):
        data = [
            {"values": np.array([1, 2, 3])},
            {"values": np.array([4, 5, 6])},
        ]
        fig = stacked_bar_plot(data, ["A", "B", "C"])
        assert isinstance(fig, plt.Figure)
