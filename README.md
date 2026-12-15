# Projet 2 – Attrition chez TechNova Partners

Analyse exploratoire, modélisation (classification) et interprétation (SHAP) des démissions.

## Installation

```bash
uv sync
uv run jupyter lab
```

## Organisation

- `src/projet2/preparation.py` : chargement, nettoyage, jointure, features, encodage (missions 1 à 4).
- `src/projet2/evaluation.py` : seuil F-beta, validation croisée, métriques, cache (missions 4 et 5).
- Notebooks, dans l'ordre : `Mission1_…` à `Mission5_…`.

Les notebooks importent le code partagé avec `from projet2.preparation import …` et `from projet2.evaluation import …`.
Les CSV (`extrait_sirh.csv`, `extrait_eval.csv`, `extrait_sondage.csv`) sont cherchés dans `data`, `../data`, `data`, puis `.`.
 