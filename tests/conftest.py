"""Shared test fixtures for academic_plot test suite."""

import matplotlib.pyplot as plt
import pytest


@pytest.fixture(autouse=True)
def _close_figures():
    """Close all matplotlib figures after every test to prevent resource leaks."""
    yield
    plt.close("all")
