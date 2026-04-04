"""Tests for academic_plot.scatter_error module."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from academic_plot.scatter_error import errorbar_plot, multi_errorbar_plot


class TestErrorbarPlot:
    def test_returns_figure(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([4.0, 5.0, 6.0])
        fig = errorbar_plot(x, y)
        assert isinstance(fig, plt.Figure)

    def test_with_yerr(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([4.0, 5.0, 6.0])
        yerr = np.array([0.5, 0.3, 0.4])
        fig = errorbar_plot(x, y, yerr=yerr)
        assert isinstance(fig, plt.Figure)

    def test_labels(self):
        x = np.array([1.0, 2.0])
        y = np.array([4.0, 5.0])
        fig = errorbar_plot(x, y, xlabel="V", ylabel="I")
        ax = fig.axes[0]
        assert ax.get_xlabel() == "V"
        assert ax.get_ylabel() == "I"


class TestMultiErrorbarPlot:
    def test_returns_figure(self):
        datasets = [
            {"x": np.array([1, 2, 3]), "y": np.array([4, 5, 6]),
             "yerr": np.array([0.5, 0.3, 0.4])},
        ]
        fig = multi_errorbar_plot(datasets)
        assert isinstance(fig, plt.Figure)
