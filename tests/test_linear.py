"""Tests for academic_plot.linear module."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from academic_plot.linear import linear_plot, multi_line_plot


class TestLinearPlot:
    def test_returns_figure(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([4.0, 5.0, 6.0])
        fig = linear_plot(x, y)
        assert isinstance(fig, plt.Figure)

    def test_labels(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([4.0, 5.0, 6.0])
        fig = linear_plot(x, y, xlabel="Time", ylabel="Value")
        ax = fig.axes[0]
        assert ax.get_xlabel() == "Time"
        assert ax.get_ylabel() == "Value"

    def test_title(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([4.0, 5.0, 6.0])
        fig = linear_plot(x, y, title="Test Title")
        ax = fig.axes[0]
        assert ax.get_title() == "Test Title"

    def test_no_fit(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([4.0, 5.0, 6.0])
        fig = linear_plot(x, y, show_fit=False)
        assert isinstance(fig, plt.Figure)

    def test_custom_figsize(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([4.0, 5.0, 6.0])
        fig = linear_plot(x, y, figsize=(5.0, 4.0))
        assert tuple(fig.get_size_inches()) == (5.0, 4.0)


class TestMultiLinePlot:
    def test_returns_figure(self):
        datasets = [
            {"x": np.array([1, 2, 3]), "y": np.array([4, 5, 6])},
            {"x": np.array([1, 2, 3]), "y": np.array([6, 5, 4])},
        ]
        fig = multi_line_plot(datasets)
        assert isinstance(fig, plt.Figure)

    def test_labels(self):
        datasets = [
            {"x": np.array([1, 2, 3]), "y": np.array([4, 5, 6])},
        ]
        fig = multi_line_plot(datasets, xlabel="X", ylabel="Y")
        ax = fig.axes[0]
        assert ax.get_xlabel() == "X"
        assert ax.get_ylabel() == "Y"
