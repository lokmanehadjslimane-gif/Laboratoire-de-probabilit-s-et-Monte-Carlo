import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from simulations import estimate_pi, lgn_dice, running_mean, sample_means  # noqa: E402


def test_running_mean():
    assert np.allclose(running_mean(np.array([2.0, 4.0, 6.0])), [2.0, 3.0, 4.0])


def test_lgn_converges_to_expectation():
    assert abs(lgn_dice(200_000, seed=1)[-1] - 3.5) < 0.02


def test_clt_mean_and_std():
    draw = lambda rng, size: rng.exponential(1.0, size)
    m = sample_means(draw, n=50, n_experiments=20_000, seed=2)
    assert abs(m.mean() - 1.0) < 0.01
    assert abs(m.std() - 1.0 / np.sqrt(50)) < 0.01


def test_pi_within_confidence_interval():
    est, se = estimate_pi(1_000_000, seed=3)
    assert abs(est - np.pi) < 4 * se


# TODO (semaine 3) : tests pour bootstrap_ci, ab_test_simulation, beta_binomial_posterior
