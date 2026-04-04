"""Tests for remaining plot modules: radar, contour, bode, fill_between, forest, qq, heatmap, multipanel."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from academic_plot.radar import radar_plot, multi_radar_plot
from academic_plot.contour import contour_plot
from academic_plot.bode import bode_plot
from academic_plot.fill_between import confidence_band_plot, multi_confidence_band_plot
from academic_plot.forest import forest_plot
from academic_plot.qq import qq_plot
from academic_plot.heatmap import heatmap
from academic_plot.multipanel import multipanel_plot


class TestRadarPlot:
    def test_returns_figure(self):
        values = np.array([0.9, 0.85, 0.88, 0.82, 0.78])
        labels = ["A", "B", "C", "D", "E"]
        fig = radar_plot(values, labels)
        assert isinstance(fig, plt.Figure)


class TestMultiRadarPlot:
    def test_returns_figure(self):
        data = [
            {"values": [0.9, 0.8, 0.7]},
            {"values": [0.7, 0.9, 0.8]},
        ]
        fig = multi_radar_plot(data, ["X", "Y", "Z"])
        assert isinstance(fig, plt.Figure)


class TestContourPlot:
    def test_from_callable(self):
        def fn(X, Y):
            return X**2 + Y**2
        fig = contour_plot(fn)
        assert isinstance(fig, plt.Figure)

    def test_from_matrix(self):
        x = np.linspace(-3, 3, 50)
        y = np.linspace(-3, 3, 50)
        X, Y = np.meshgrid(x, y)
        Z = X**2 + Y**2
        fig = contour_plot(Z=Z, x=x, y=y)
        assert isinstance(fig, plt.Figure)

    def test_missing_data_raises(self):
        with pytest.raises(ValueError):
            contour_plot()


class TestBodePlot:
    def test_from_callable(self):
        def tf(f):
            s = 1j * 2 * np.pi * f
            return 1.0 / (s + 1)
        fig = bode_plot(tf)
        assert isinstance(fig, plt.Figure)

    def test_from_arrays(self):
        freq = np.logspace(0, 3, 100)
        mag = -20 * np.log10(freq / 100 + 1)
        phase = -np.degrees(np.arctan(freq / 100))
        fig = bode_plot(freq=freq, mag=mag, phase=phase)
        assert isinstance(fig, plt.Figure)

    def test_missing_data_raises(self):
        with pytest.raises(ValueError):
            bode_plot()


class TestConfidenceBandPlot:
    def test_returns_figure(self):
        x = np.linspace(0, 10, 30)
        y = np.sin(x)
        fig = confidence_band_plot(x, y, y - 0.5, y + 0.5)
        assert isinstance(fig, plt.Figure)

    def test_labels(self):
        x = np.linspace(0, 5, 20)
        y = x * 2
        fig = confidence_band_plot(x, y, y - 1, y + 1, xlabel="t", ylabel="v")
        ax = fig.axes[0]
        assert ax.get_xlabel() == "t"
        assert ax.get_ylabel() == "v"


class TestMultiConfidenceBandPlot:
    def test_returns_figure(self):
        x = np.linspace(0, 5, 20)
        datasets = [
            {"x": x, "y": x, "y_low": x - 1, "y_high": x + 1},
        ]
        fig = multi_confidence_band_plot(datasets)
        assert isinstance(fig, plt.Figure)


class TestForestPlot:
    def test_returns_figure(self):
        labels = ["A", "B", "C"]
        est = np.array([0.45, 0.62, 0.38])
        lo = np.array([0.20, 0.40, 0.15])
        hi = np.array([0.70, 0.84, 0.61])
        fig = forest_plot(labels, est, lo, hi)
        assert isinstance(fig, plt.Figure)

    def test_with_summary(self):
        labels = ["A", "B"]
        est = np.array([0.5, 0.6])
        lo = np.array([0.3, 0.4])
        hi = np.array([0.7, 0.8])
        fig = forest_plot(labels, est, lo, hi,
                          summary_estimate=0.55, summary_ci=(0.4, 0.7))
        assert isinstance(fig, plt.Figure)


class TestQQPlot:
    def test_returns_figure(self):
        data = np.random.normal(0, 1, 100)
        fig = qq_plot(data)
        assert isinstance(fig, plt.Figure)

    def test_title_default(self):
        data = np.random.normal(0, 1, 50)
        fig = qq_plot(data)
        ax = fig.axes[0]
        assert ax.get_title() == "Q-Q Plot"


class TestHeatmap:
    def test_returns_figure(self):
        C = np.random.randn(4, 4)
        fig = heatmap(C)
        assert isinstance(fig, plt.Figure)

    def test_auto_figsize(self):
        C = np.random.randn(3, 5)
        fig = heatmap(C, figsize=None)
        assert isinstance(fig, plt.Figure)


class TestMultipanelPlot:
    def test_returns_figure(self):
        panels = [
            {"plot_fn": lambda ax: ax.plot([1, 2, 3], [1, 4, 9]),
             "title": "Curve"},
        ]
        fig = multipanel_plot(panels, nrows=1, ncols=1)
        assert isinstance(fig, plt.Figure)

    def test_too_many_panels_raises(self):
        panels = [
            {"plot_fn": lambda ax: None},
            {"plot_fn": lambda ax: None},
        ]
        with pytest.raises(ValueError, match="Too many panels"):
            multipanel_plot(panels, nrows=1, ncols=1)
