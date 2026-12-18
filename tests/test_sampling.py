"""Two independent controls for the known-law example and Pearson survival."""

import math

import pytest

from pulsespec.law import _survival, demo


def test_counterexample():
    rows = demo()
    for name, row in rows.items():
        counts = row["counts"]
        n = sum(counts)
        assert abs((counts[2] + counts[3]) / n - 0.5) < 0.02
        assert abs((counts[1] + counts[3]) / n - 0.5) < 0.02
        p = 0.8 if name == "correct" else 0.68
        assert abs((counts[0] + counts[3]) / n - p) < 0.02


def test_gamma_recurrence():
    for x in [0.01, 1.0, 19.0, 100.0]:
        assert _survival(x, 4) == pytest.approx(math.exp(-x / 2) * (1 + x / 2))
        assert _survival(x, 3) == pytest.approx(
            math.erfc(math.sqrt(x / 2)) + math.sqrt(2 * x / math.pi) * math.exp(-x / 2)
        )
