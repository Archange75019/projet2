"""Préparation des données (missions 1 et 2), réutilisable depuis n'importe quel notebook.

    from projet2.preparation import charger_df_central, preparer_X_y_brut, construire_preprocesseur
"""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

CIBLE = "a_quitte_l_entreprise"
ID_COL = "id_employee"

# --- Typologie des colonnes (mission 2) ---
NUM_QUANTI = ["age", "revenu_mensuel", "nombre_experiences_precedentes", "annee_experience_totale",
              "annees_dans_l_entreprise", "annees_dans_le_poste_actuel", "annees_depuis_la_derniere_promotion",
              "annees_sous_responsable_actuel", "distance_domicile_travail", "nb_formations_suivies",
              "nombre_participation_pee", "augmentation_salaire_pct"]
NUM_ORDINALES = ["niveau_education", "niveau_hierarchique_poste", "note_evaluation_precedente",
                 "note_evaluation_actuelle", "satisfaction_employee_environnement",
                 "satisfaction_employee_nature_travail", "satisfaction_employee_equipe",
                 "satisfaction_employee_equilibre_pro_perso"]
NUM_CANDIDATES = NUM_QUANTI + NUM_ORDINALES
QUALI_ORDINALE = ["frequence_deplacement"]
ORDRE_DEPLACEMENT = ["Aucun", "Occasionnel", "Frequent"]
QUALI_ONEHOT = ["heures_supp", "poste", "domaine_etude"]

COLS_A_SUPPRIMER = ["niveau_hierarchique_poste", "departement",
                    "annees_dans_le_poste_actuel", "annees_sous_responsable_actuel"]
# Variables exclues de la modélisation : critères de non-discrimination (et leurs dérivés).
SENSIBLES = ["age", "genre", "statut_marital", "celibataire_junior"]
RATIOS = ["part_anciennete_dans_le_poste", "part_anciennete_sous_manager"]
NUM_FINAL = [c for c in NUM_CANDIDATES if c not in COLS_A_SUPPRIMER + SENSIBLES] + RATIOS
FEATURES_BRUTES = NUM_FINAL + QUALI_ORDINALE + QUALI_ONEHOT


def trouver_data_dir():
    """Cherche les CSV à côté du module (src/projet2/data), puis dans ../data, data, ."""
    candidats = [Path(__file__).parent / "data", Path("../data"), Path("data"), Path("")]
    for p in candidats:
        if (p / "extrait_sirh.csv").exists():
            return p
    raise FileNotFoundError("extrait_sirh.csv introuvable. Dossiers testés : "
                            + ", ".join(str(p.resolve()) for p in candidats))


def charger_df_central(data_dir=None):
    """Nettoyage + jointure de l'étape 1 : 1 ligne = 1 employé."""
    data_dir = Path(data_dir) if data_dir else trouver_data_dir()
    sirh = pd.read_csv(data_dir / "extrait_sirh.csv")
    ev = pd.read_csv(data_dir / "extrait_eval.csv")
    sond = pd.read_csv(data_dir / "extrait_sondage.csv")

    ev["id_employee"] = ev["eval_number"].apply(lambda x: int(str(x).replace("E_", "").strip()))
    ev["augmentation_salaire_pct"] = ev["augementation_salaire_precedente"].apply(
        lambda x: float(str(x).replace("%", "").replace(",", ".").strip()))
    ev["heures_supp"] = ev["heure_supplementaires"].apply(lambda x: str(x).strip())
    ev["heures_supp_bin"] = ev["heures_supp"].apply(lambda x: 1 if x == "Oui" else 0)
    ev = ev.drop(columns=["eval_number", "augementation_salaire_precedente", "heure_supplementaires"])

    sond["a_quitte_bin"] = sond["a_quitte_l_entreprise"].apply(lambda x: 1 if str(x).strip() == "Oui" else 0)
    sond = (sond.rename(columns={"annes_sous_responsable_actuel": "annees_sous_responsable_actuel"})
            .drop(columns=["nombre_employee_sous_responsabilite", "ayant_enfants"]))
    sirh = sirh.drop(columns=["nombre_heures_travailless"])

    central = (sirh.merge(sond, left_on="id_employee", right_on="code_sondage", how="inner", validate="one_to_one")
               .merge(ev, on="id_employee", how="inner", validate="one_to_one")
               .drop(columns="code_sondage")
               .set_index("id_employee", drop=False).rename_axis(None))
    assert len(central) == len(sirh) and central.isna().sum().sum() == 0
    return central


def ajouter_ratios_anciennete(df):
    """Part de l'ancienneté passée dans le poste / sous le manager actuels (0 an d'ancienneté -> ratio 1)."""
    d = df.copy()
    anc = d["annees_dans_l_entreprise"].where(d["annees_dans_l_entreprise"] > 0)
    d["part_anciennete_dans_le_poste"] = (d["annees_dans_le_poste_actuel"] / anc).fillna(1.0)
    d["part_anciennete_sous_manager"] = (d["annees_sous_responsable_actuel"] / anc).fillna(1.0)
    return d


# --- Feature engineering de la mission 4 ---
SATISFACTIONS = ["satisfaction_employee_environnement", "satisfaction_employee_nature_travail",
                 "satisfaction_employee_equipe", "satisfaction_employee_equilibre_pro_perso"]
NOUVELLES = ["experiences_par_an", "anciennete_sur_experience", "revenu_par_an_experience", "stagnation_promotion",
             "satisfaction_moyenne", "satisfaction_min", "evolution_note", "heures_supp_x_deplacement"]
assert not set(SENSIBLES) & set(NUM_FINAL + QUALI_ONEHOT + NOUVELLES)
NUM_BASE = NUM_FINAL                      # variables de la mission 2
NUM_FE = NUM_FINAL + NOUVELLES            # + feature engineering de la mission 4


def ajouter_features_metier(df):
    """Ratios d'ancienneté + nouvelles features métier. Calcul ligne par ligne : aucune statistique globale,
    aucune cible, donc pas de fuite d'information avant le découpage train/test."""
    d = ajouter_ratios_anciennete(df)
    d["experiences_par_an"] = d["nombre_experiences_precedentes"] / (d["annee_experience_totale"] + 1)
    d["anciennete_sur_experience"] = d["annees_dans_l_entreprise"] / (d["annee_experience_totale"] + 1)
    d["revenu_par_an_experience"] = d["revenu_mensuel"] / (d["annee_experience_totale"] + 1)
    d["stagnation_promotion"] = d["annees_depuis_la_derniere_promotion"] / (d["annees_dans_l_entreprise"] + 1)
    d["satisfaction_moyenne"] = d[SATISFACTIONS].mean(axis=1)
    d["satisfaction_min"] = d[SATISFACTIONS].min(axis=1)
    d["evolution_note"] = d["note_evaluation_actuelle"] - d["note_evaluation_precedente"]
    d["heures_supp_x_deplacement"] = ((d["heures_supp"] == "Oui") & (d["frequence_deplacement"] == "Frequent")).astype(int)
    return d


def construire_cible(df, cible=CIBLE):
    """1 = a quitté l'entreprise, 0 = est resté."""
    return (df[cible].str.strip() == "Oui").astype(int).rename("a_quitte")


def preparer_X_y_brut(df_central, avec_nouvelles=False):
    """(X_brut, y) : features sélectionnées + ratios, qualitatives encore en texte (pas d'encodage).

    `avec_nouvelles=True` ajoute les features métier de la mission 4 (colonnes NOUVELLES).
    On encode plus tard, DANS un Pipeline ajusté sur le train uniquement.
    """
    if avec_nouvelles:
        df = ajouter_features_metier(df_central)
        return df[FEATURES_BRUTES + NOUVELLES].copy(), construire_cible(df)
    df = ajouter_ratios_anciennete(df_central)
    return df[FEATURES_BRUTES].copy(), construire_cible(df)


def construire_preprocesseur(standardiser=False, colonnes_num=None, standardiser_ordinal=None):
    """ColumnTransformer : ordinal + one-hot (drop='first') ; numérique standardisé si `standardiser`.

    `colonnes_num` : colonnes numériques conservées (défaut NUM_FINAL ; NUM_FE pour la mission 4).
    `standardiser_ordinal` : standardise aussi `frequence_deplacement` (défaut : valeur de `standardiser`).
    """
    colonnes_num = NUM_FINAL if colonnes_num is None else colonnes_num
    if standardiser_ordinal is None:
        standardiser_ordinal = standardiser
    scaler = StandardScaler if standardiser else (lambda: "passthrough")
    ordinal = OrdinalEncoder(categories=[ORDRE_DEPLACEMENT])
    bloc_ordinal = make_pipeline(ordinal, StandardScaler()) if (standardiser and standardiser_ordinal) else ordinal
    return ColumnTransformer(
        transformers=[
            ("ordinal", bloc_ordinal, QUALI_ORDINALE),
            ("onehot", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), QUALI_ONEHOT),
            ("num", scaler(), colonnes_num),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def preparer_X_y(df_central):
    """Version mission 2 : encode tout le jeu d'un coup (pratique pour explorer, pas pour évaluer un modèle)."""
    X_brut, y = preparer_X_y_brut(df_central)
    X = construire_preprocesseur().fit_transform(X_brut)
    X.index = X_brut.index
    return X, y


def controler_X_y(X, y):
    """Vérifie que (X, y) peuvent être passés à fit() sans erreur ni fuite de la cible."""
    assert isinstance(X, pd.DataFrame) and isinstance(y, pd.Series)
    assert len(X) == len(y) and X.index.equals(y.index), "X et y non alignés"
    assert X.select_dtypes(exclude="number").empty, "colonnes non numériques dans X"
    assert not X.isna().any().any(), "valeurs manquantes dans X"
    assert X.columns.is_unique, "noms de colonnes dupliqués"
    interdites = {ID_COL, CIBLE, "a_quitte_bin", "heures_supp_bin", "departement"}
    assert not interdites & set(X.columns), "colonne interdite dans X (identifiant, cible ou doublon)"
    assert set(y.unique()) == {0, 1}
    return True
