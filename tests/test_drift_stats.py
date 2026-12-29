import numpy as np

from src.agents.drift_stats import ks, psi


def test_same_distribution_has_low_psi():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(0, 1, 2000), rng.normal(0, 1, 500)) < 0.1


def test_shift_is_detected():
    rng = np.random.default_rng(0)
    ref, live = rng.normal(0, 1, 2000), rng.normal(2, 1, 500)
    assert psi(ref, live) > 0.25 and ks(ref, live)[1] < 0.01
