# Laboratoire de probabilités et Monte Carlo

> Vérifier par simulation les grands théorèmes de probabilités (LGN, TCL), estimer des quantités par Monte Carlo (π, intervalles de confiance bootstrap, puissance d'un test A/B), puis appliquer tests statistiques et inférence bayésienne à des données réelles.
> Stack : Python, NumPy, SciPy, Pandas, Matplotlib, pytest

<!-- RÉSULTAT CHIFFRÉ À REMPLIR À LA FIN, par exemple : « Estimation de π à ±0,003 avec 10^6 points ; puissance du test A/B : 80 % à n = 1 500 par groupe » -->

![TCL](reports/figures/tcl_exponentielle.png)

## Problème

Pourquoi les méthodes statistiques du Machine Learning fonctionnent-elles ? Ce projet vérifie numériquement les résultats du cours puis les utilise sur un cas concret. *(À compléter : ta motivation en 3 phrases.)*

## Données

Partie 1 : données simulées. Partie 3 : [Student Performance (UCI)](https://archive.ics.uci.edu/dataset/320/student+performance), voir `data/README.md`.

## Méthode et avancement

- [x] **Partie 1** : loi des grands nombres, TCL, estimation de π (`src/simulations.py`)
- [ ] **Partie 2** : bootstrap, test A/B simulé, mise à jour bayésienne Bêta-Binomiale
- [ ] **Partie 3** : tests t et χ² sur Student Performance, corrélation et régression simple
- [ ] **Partie 4** : rapport de synthèse, comparaison p-value simulée / théorique

## Résultats

*(Tableaux et graphiques à ajouter au fil des parties.)*

## Conclusion et limites

*(À rédiger.)*

## Installation et exécution

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make figures   # génère reports/figures/
make test
```

## Structure du projet

```text
src/            code réutilisable (simulations.py, run_part1.py)
tests/          tests pytest
notebooks/      exploration (partie 3)
reports/figures graphiques utilisés dans le README
data/           données téléchargées (ignorées par Git)
```
