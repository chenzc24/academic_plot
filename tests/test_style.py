"""Tests for academic_plot.style module."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest

from academic_plot.style import (
    COLORS,
    LINESTYLES,
    MARKERS,
    PALETTE,
    apply_style,
    color_cycle,
    savefig,
)


class TestCOLORS:
    """Validate the colour palette integrity."""

    def test_count(self):
        assert len(COLORS) == 10

    def test_all_valid_hex(self):
        for name, hexval in COLORS.items():
            assert hexval.startswith("#"), f"{name} is not a hex colour"
            assert len(hexval) == 7, f"{name} hex colour has wrong length"

    def test_semantic_keys(self):
        expected = {"blue", "red", "green", "orange", "purple",
                    "teal", "brown", "pink", "gray", "olive"}
        assert set(COLORS.keys()) == expected


class TestPALETTE:
    def test_matches_colors_values(self):
        assert PALETTE == list(COLORS.values())

    def test_length(self):
        assert len(PALETTE) == 10


class TestMARKERS:
    def test_length(self):
        assert len(MARKERS) == 10


class TestLINESTYLES:
    def test_length(self):
        assert len(LINESTYLES) == 4


class TestApplyStyle:
    def test_sets_rcParams(self):
        apply_style()
        assert mpl.rcParams["font.family"] == ["sans-serif"]
        assert mpl.rcParams["axes.linewidth"] == 0.6
        assert mpl.rcParams["xtick.direction"] == "in"
        assert mpl.rcParams["ytick.direction"] == "in"
        assert mpl.rcParams["xtick.top"] is True
        assert mpl.rcParams["ytick.right"] is True
        assert mpl.rcParams["savefig.dpi"] == 600

    def test_idempotent(self):
        apply_style()
        apply_style()
        assert mpl.rcParams["font.size"] == 8


class TestColorCycle:
    def test_small_n(self):
        result = color_cycle(3)
        assert len(result) == 3
        assert result[0] == PALETTE[0]
        assert result[1] == PALETTE[1]
        assert result[2] == PALETTE[2]

    def test_exact_palette_length(self):
        result = color_cycle(10)
        assert result == PALETTE

    def test_wraps_around(self):
        result = color_cycle(12)
        assert result[10] == PALETTE[0]
        assert result[11] == PALETTE[1]

    def test_zero(self):
        assert color_cycle(0) == []


class TestSavefig:
    def test_saves_png(self, tmp_path):
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3])
        paths = savefig(fig, "test", out_dir=tmp_path, formats=("png",))
        assert len(paths) == 1
        assert paths[0].exists()
        assert paths[0].suffix == ".png"

    def test_saves_multiple_formats(self, tmp_path):
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3])
        paths = savefig(fig, "test", out_dir=tmp_path, formats=("png", "svg"))
        assert len(paths) == 2
        for p in paths:
            assert p.exists()

    def test_creates_output_dir(self, tmp_path):
        out = tmp_path / "nested" / "dir"
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3])
        paths = savefig(fig, "test", out_dir=out, formats=("png",))
        assert paths[0].exists()
