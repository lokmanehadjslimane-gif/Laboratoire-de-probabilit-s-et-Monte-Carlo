"""Simulations de probabilités : loi des grands nombres, TCL, estimation de pi."""
from __future__ import annotations

import numpy as np


def running_mean(samples: np.ndarray) -> np.ndarray:
    """Moyenne empirique après n tirages, pour n = 1..len(samples)."""
    return np.cumsum(samples) / np.arange(1, len(samples) + 1)


def lgn_dice(n: int, seed: int = 0) -> np.ndarray:
    """Loi des grands nombres : moyenne courante d'un dé équilibré (E[X] = 3.5)."""
    rng = np.random.default_rng(seed)
    return running_mean(rng.integers(1, 7, size=n))


def sample_means(draw, n: int, n_experiments: int, seed: int = 0) -> np.ndarray:
    """Moyennes de `n_experiments` échantillons de taille `n`.

    `draw(rng, size)` doit renvoyer un tableau de tirages d'une loi donnée.
    """
    rng = np.random.default_rng(seed)
    return draw(rng, (n_experiments, n)).mean(axis=1)


def estimate_pi(n: int, seed: int = 0) -> tuple[float, float]:
    """Estime pi par Monte Carlo : P(point du carré [0,1]^2 dans le quart de disque) = pi/4.

    Renvoie (estimation, erreur-type). Pour une proportion p̂ de n tirages,
    l'erreur-type de 4*p̂ est 4*sqrt(p̂(1-p̂)/n).
    """
    rng = np.random.default_rng(seed)
    x, y = rng.random(n), rng.random(n)
    p_hat = np.mean(x**2 + y**2 <= 1.0)
    return 4.0 * p_hat, 4.0 * np.sqrt(p_hat * (1.0 - p_hat) / n)


# ---------------------------------------------------------------------------
# À TOI DE JOUER (semaine 3 du programme) : écris ces fonctions, puis les tests
# correspondants dans tests/test_simulations.py avant de regarder une solution.
# ---------------------------------------------------------------------------


def bootstrap_ci(data: np.ndarray, stat=np.mean, n_boot: int = 10_000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Intervalle de confiance bootstrap (percentiles) pour `stat(data)`.

    Idée : rééchantillonner `data` avec remise n_boot fois, calculer `stat`
    à chaque fois, prendre les quantiles alpha/2 et 1 - alpha/2.
    """
    raise NotImplementedError


def ab_test_simulation(p_a: float, p_b: float, n: int, n_sim: int = 5_000,
                       seed: int = 0) -> float:
    """Puissance empirique d'un test A/B : part des simulations où le test
    de proportions détecte (p-value < 0.05) la différence p_a vs p_b."""
    raise NotImplementedError


def beta_binomial_posterior(successes: int, trials: int,
                            a0: float = 1.0, b0: float = 1.0) -> tuple[float, float]:
    """Loi a posteriori Beta(a0 + succès, b0 + échecs) d'une proportion.

    Renvoie les paramètres (a, b). Démontre-le au tableau : pourquoi la loi
    Bêta est dite « conjuguée » de la loi binomiale ?
    """
    raise NotImplementedError
