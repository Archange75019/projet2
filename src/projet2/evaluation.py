"""Outils d'évaluation partagés par les missions 4 et 5 : seuil, validation croisée, métriques, cache.

    from projet2.evaluation import SEED, BETA, meilleur_seuil, valider_croisee, metriques, avec_cache
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, f1_score, fbeta_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

SEED = 42
BETA = 2    # le rappel pèse BETA fois plus que la précision (hypothèse métier à valider avec les RH)


def meilleur_seuil(y_vrai, proba, beta=BETA, avec_courbe=False):
    """Seuil qui maximise le F-beta sur les prédictions fournies.

    Renvoie le seuil seul (mission 5) ou, avec `avec_courbe=True`, le couple (seuil, courbe complète) (mission 4).
    """
    prec, rap, seuils = precision_recall_curve(y_vrai, proba)
    prec, rap = prec[:-1], rap[:-1]
    f_beta = (1 + beta**2) * prec * rap / (beta**2 * prec + rap + 1e-12)
    seuil = seuils[f_beta.argmax()]
    if not avec_courbe:
        return seuil
    return seuil, pd.DataFrame({"seuil": seuils, "précision": prec, "rappel": rap, "f_beta": f_beta})


def metriques(modele, X_, y_, seuil=0.5, beta=BETA):
    """Métriques seuil-indépendantes (AP, ROC AUC) et au seuil donné (précision, rappel, F1, F-beta)."""
    proba = modele.predict_proba(X_)[:, 1]
    pred = (proba >= seuil).astype(int)
    return {"précision": precision_score(y_, pred, zero_division=0), "rappel": recall_score(y_, pred),
            "f1": f1_score(y_, pred), "f2": fbeta_score(y_, pred, beta=beta),
            "average_precision": average_precision_score(y_, proba), "roc_auc": roc_auc_score(y_, proba)}


def valider_croisee(pipeline, X_, y_, cv, seuil=0.5, beta=BETA):
    """Validation croisée manuelle : une ligne de métriques par fold (pour calculer moyenne et écart-type)."""
    lignes = []
    for i_app, i_val in cv.split(X_, y_):
        modele = clone(pipeline).fit(X_.iloc[i_app], y_.iloc[i_app])
        proba = modele.predict_proba(X_.iloc[i_val])[:, 1]
        pred = (proba >= seuil).astype(int)
        yv = y_.iloc[i_val]
        lignes.append({"average_precision": average_precision_score(yv, proba),
                       "roc_auc": roc_auc_score(yv, proba),
                       "précision": precision_score(yv, pred, zero_division=0),
                       "rappel": recall_score(yv, pred, zero_division=0),
                       "f1": f1_score(yv, pred, zero_division=0),
                       "f2": fbeta_score(yv, pred, beta=beta, zero_division=0)})
    return pd.DataFrame(lignes)


def avec_cache(nom, fonction, dossier="cache"):
    """Calcule `fonction()` une fois et la relit ensuite depuis `dossier/nom.joblib` (supprimer le dossier pour recalculer)."""
    dossier = Path(dossier)
    dossier.mkdir(exist_ok=True)
    fichier = dossier / f"{nom}.joblib"
    if fichier.exists():
        return joblib.load(fichier)
    resultat = fonction()
    joblib.dump(resultat, fichier)
    return resultat
