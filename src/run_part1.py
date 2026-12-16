"""Partie 1 : génère les figures LGN, TCL et estimation de pi dans reports/figures/."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from simulations import estimate_pi, lgn_dice, sample_means

FIG = Path(__file__).resolve().parent.parent / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def fig_lgn() -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for seed in range(5):
        ax.plot(lgn_dice(5_000, seed=seed), lw=1, alpha=0.8)
    ax.axhline(3.5, color="black", ls="--", label="E[X] = 3,5")
    ax.set(xscale="log", xlabel="Nombre de lancers n", ylabel="Moyenne empirique",
           title="Loi des grands nombres : 5 suites de lancers de dé")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "lgn_de.png", dpi=150)
    plt.close(fig)


def fig_tcl() -> None:
    """TCL sur une loi asymétrique : exponentielle de paramètre 1 (moyenne 1, variance 1)."""
    draw = lambda rng, size: rng.exponential(1.0, size)
    sizes = [1, 2, 5, 30]
    fig, axes = plt.subplots(1, len(sizes), figsize=(12, 3), sharey=True)
    for ax, n in zip(axes, sizes):
        m = sample_means(draw, n=n, n_experiments=20_000, seed=n)
        ax.hist(m, bins=60, density=True, alpha=0.7)
        xs = np.linspace(m.min(), m.max(), 200)
        ax.plot(xs, stats.norm.pdf(xs, 1.0, 1.0 / np.sqrt(n)), "k", lw=1.2)
        ax.set_title(f"n = {n}")
    axes[0].set_ylabel("Densité")
    fig.suptitle("TCL : moyennes d'échantillons d'une loi exponentielle vs loi normale limite")
    fig.tight_layout()
    fig.savefig(FIG / "tcl_exponentielle.png", dpi=150)
    plt.close(fig)


def fig_pi() -> None:
    ns = np.logspace(2, 6, 9).astype(int)
    est = [estimate_pi(n, seed=1) for n in ns]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(ns, [e[0] for e in est], yerr=[1.96 * e[1] for e in est], fmt="o-", capsize=3)
    ax.axhline(np.pi, color="black", ls="--", label="π")
    ax.set(xscale="log", xlabel="Nombre de points n", ylabel="Estimation de π",
           title="Monte Carlo : estimation de π (IC à 95 %)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "pi_monte_carlo.png", dpi=150)
    plt.close(fig)
    print("n = 1 000 000 ->", est[-1][0], "+/-", 1.96 * est[-1][1])


if __name__ == "__main__":
    fig_lgn()
    fig_tcl()
    fig_pi()
    print("Figures écrites dans", FIG)
