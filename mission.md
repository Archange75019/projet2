# Projet Machine Learning – Analyse et Modélisation

## Mission 1 : Étape 1 – Effectuez une analyse exploratoire des fichiers de données

### Prérequis
- Avoir préparé un environnement virtuel Python avec tous les packages spécifiés dans la partie importation du notebook template.
- Avoir créé un notebook (via JupyterLab, Jupyter, VSCode ou Google Colab) dédié au projet.

### Résultats attendus
- Un **DataFrame central**, issu d’une jointure entre les fichiers de départ.
- Des cellules au sein du notebook pour calculer des **statistiques descriptives** sur les fichiers de départ et le fichier central, dans l’objectif de faire ressortir des différences clés entre les employés.
- Des cellules au sein du notebook pour générer des **graphiques**, dans l’objectif de faire ressortir des différences clés entre les employés.

### Recommandations
- Identifier et nettoyer les colonnes qui correspondent à des informations quantitatives ou qualitatives.
- Prendre l’habitude d’utiliser la méthode `.apply()` de Pandas pour nettoyer vos colonnes.
- Commencer par des statistiques descriptives simples sur chacun des trois fichiers.
- Identifier les colonnes permettant de réaliser des jointures entre les 3 fichiers.
- Bien choisir le type de graphique en fonction des colonnes que vous voulez analyser (quanti vs quanti, quanti vs quali, quali vs quali, etc.).

### Points de vigilance
- Ne pas se précipiter vers l’analyse avant d’avoir bien compris le libellé et le contenu des colonnes.
- Déterminer quel type de jointure sera le plus adapté pour rapprocher les fichiers (`left`, `inner`, etc.).

### Ressources
- [Améliorez un jeu de données](https://openclassrooms.edu/fr/courses/8063076-initiez-vous-au-machine-learning/8299343-ameliorez-un-jeu-de-donnees)
- [Comprehensive Data Exploration with Python](https://www.kaggle.com/code/pmarcelino/comprehensive-data-exploration-with-python)

---

## Mission 2 : Étape 2 – Préparez la donnée pour la modélisation

### Prérequis
- Avoir finalisé l’étape 1.

### Résultats attendus
- Un **DataFrame** contenant vos features prêtes pour la modélisation (autrement dit : un DataFrame qui peut être injecté dans une méthode `fit()` de sklearn sans erreur). Ce DataFrame est traditionnellement appelé **X**.
- Un **Pandas Series** contenant votre colonne cible (traditionnellement appelée **y**).
- Idéalement, des fonctions Python permettant de réaliser les transformations sur le fichier central de l’étape 1 pour obtenir les deux données `X` et `y`. Le cas échéant, des cellules dans le notebook permettant de réaliser ces transformations.

> **Conseil** : Prenez l’habitude le plus rapidement possible d’utiliser des fonctions pour reproduire les opérations récurrentes dans les projets ML, comme le feature engineering par exemple.

### Recommandations
- Utiliser une matrice de corrélation de **Pearson**, pour éliminer les fortes corrélations linéaires entre features.
- Tracer un **pairplot** pour mesurer l’intensité des corrélations non-linéaires s’il y en a. Vous pouvez également compléter le pairplot avec une matrice de corrélation de **Spearman**.
- Sélectionner une méthode d’encoding adaptée pour les features qualitatives en fonction de leur sens métier.

### Points de vigilance
- Bien comprendre quand utiliser un `OneHotEncoder` ou une autre méthode d’encodage pour les features qualitatives.
- Bien comprendre quels types de features peuvent être inclus dans le calcul d’une matrice de corrélation.
- Déterminer quel type de jointure sera la plus adaptée pour rapprocher les fichiers (`left`, `inner`, etc.).

### Ressources
- [Transformez les variables pour faciliter l’apprentissage du modèle](https://openclassrooms.edu/fr/courses/8063076-initiez-vous-au-machine-learning-1/8299647-transformez-les-variables-pour-faciliter-lapprentissage-du-modele)
- [Préparez vos données pour un modèle supervisé](https://openclassrooms.edu/fr/courses/8431846-maitrisez-lapprentissage-supervise/8500956-preparez-vos-donnees-pour-un-modele-supervise)

---

## Mission 3 : Étape 3 – Réalisez un premier modèle de classification

### Prérequis
- Avoir réalisé l’étape 2.

### Résultats attendus
- Des jeux d’apprentissage et de test (traditionnellement nommés `X_train`, `X_test`, `y_train`, `y_test`).
- Trois modèles entraînés sur les jeux d’apprentissage :
  - un modèle **Dummy**
  - un modèle **linéaire**
  - un modèle **non-linéaire**
- Des métriques d’évaluation calculées pour chaque modèle, sur le jeu d’apprentissage et le jeu de test.
- Des cellules de code au sein du notebook, permettant d’obtenir les résultats attendus cités plus haut.

### Recommandations
- Commencer par réaliser une séparation train/test simple ou une validation croisée simple.
- Commencer par entraîner d’abord un modèle Dummy, puis un modèle linéaire, avant d’entraîner un modèle non-linéaire. Cela vous permettra d’évaluer la difficulté et la “non-linéarité” du jeu de données.
- Concernant le modèle non-linéaire, nous recommandons d’utiliser des modèles à base d’arbre (`RandomForest`, `XGBoost` ou `CatBoost` sont les plus connus).
- À minima, vous devez calculer les métriques d’évaluation incontournables en classification : **matrice de confusion**, **rappel** et **précision**. Le `classification_report()` de sklearn peut vous aider.
- Interpréter la performance du modèle sur la base des scores (présence d’overfit ou non, capacité d’éviter les faux positifs ou faux négatifs) et du modèle étalon Dummy.

### Points de vigilance
- Il est important de calculer les métriques d’évaluation sur le jeu d’apprentissage **en plus** du jeu de test. Sinon, vous n’allez pas pouvoir mesurer l’overfitting du modèle.
- Ne pas confondre les métriques d’évaluation **accuracy** et **precision**.

### Ressources
- [Découvrez les concepts clés](https://openclassrooms.edu/fr/courses/8431846-maitrisez-lapprentissage-supervise/8500811-decouvrez-les-concepts-cles)
- [Commencez par un modèle étalon ou benchmark](https://openclassrooms.edu/fr/courses/8431846-maitrisez-lapprentissage-supervise/8501181-commencez-par-un-modele-etalon-ou-benchmark)

---

## Mission 4 : Étape 4 – Améliorez l’approche de classification

### Prérequis
- Avoir terminé l’étape 3.

### Résultat attendu
Une modélisation qui tient compte du **déséquilibre des classes** de votre jeu de données ainsi que du **contexte métier**. À savoir :

- Des jeux d’apprentissage et de test (`X_train`, `X_test`, `y_train`, `y_test`) issus d’une **stratification** et avec des features supplémentaires par rapport aux données d’origine.
- Un modèle non-linéaire entraîné sur le jeu d’apprentissage et testé sur le jeu de test.
- Des métriques et graphiques d’évaluation calculés en **validation croisée** et interprétés de manière cohérente avec le contexte métier.
- Des cellules de code au sein du notebook, permettant d’obtenir les résultats attendus cités plus haut.

### Recommandations
- Avant toute implémentation en code, mettre sur le papier votre approche de modélisation (méthodologie de découpage, métriques nécessaires, etc.).
- Capitaliser sur les fonctions existantes dans sklearn et privilégier leur utilisation (notamment pour la stratification), à moins que votre méthodologie soit très personnalisée.
- Pendant votre validation croisée, stocker les métriques de chaque itération de Fold dans une liste. Il est très utile de calculer une **moyenne** ainsi qu’un **écart-type** sur ces listes.
- Utiliser la **courbe précision-rappel** pour déterminer le seuil optimal que doit utiliser votre modèle.
- Si vous êtes déjà à l’aise, vous pouvez vous intéresser aux **pipelines** de sklearn pour mieux organiser vos modélisations.
- Une fois les étapes précédentes sécurisées, réaliser du **feature engineering** pour tenter d’améliorer les performances.
- Utiliser des modèles non-linéaires où l’on peut pondérer l’importance des classes (avec l’hyperparamètre `class_weight`).
- Si les efforts précédents ne suffisent pas, implémenter des méthodes d’**undersampling** ou d’**oversampling** avec le package `imblearn`.
- Interpréter de nouveau la performance du modèle.

### Points de vigilance
- Vous allez rentrer dans une phase très itérative. Gardez votre code organisé en sections pour bien séparer vos différentes expérimentations. Il est particulièrement utile d’utiliser des **fonctions** pour encapsuler les analyses récurrentes.
- Nuancez votre interprétation de la performance du modèle en fonction du **contexte métier** (ex. : éviter des faux positifs est-il plus important qu’éviter des faux négatifs ?).
- Attention à l’impact du déséquilibre des classes sur l’interprétation de certaines métriques très utilisées, comme l’**accuracy** ou encore la courbe **ROC** et son **AUC**.

### Ressources
- [Préparez vos données pour un modèle supervisé](https://openclassrooms.edu/fr/courses/8431846-maitrisez-lapprentissage-supervise/8500956-preparez-vos-donnees-pour-un-modele-supervise)
- [Évaluez de manière plus poussée vos modèles de classification](https://openclassrooms.edu/fr/courses/8431846-maitrisez-lapprentissage-supervise/8501411-evaluez-de-maniere-plus-poussee-vos-modeles-de-classification)
- [Undersampling algorithms for imbalanced classification](https://machinelearningmastery.com/undersampling-algorithms-for-imbalanced-classification/)
- [SMOTE oversampling for imbalanced classification](https://machinelearningmastery.com/smote-oversampling-for-imbalanced-classification/)

---

## Mission 5 : Étape 5 – Optimisez et interprétez le comportement du modèle

### Prérequis
- Avoir terminé l’étape 4.

### Résultats attendus
- Un modèle non-linéaire issu d’un process de **fine-tuning**.
- Des graphiques permettant de comprendre l’impact des features sur le modèle, sur le plan **global** comme **local**.
- Des cellules de code au sein du notebook permettant de :
  - Lancer une recherche d’hyperparamètres pour fine-tuner le modèle,
  - Lancer le calcul des features importances locale et globale.

### Recommandations
- Reprenez les mêmes principes que le projet 3 (si vous suivez ce parcours dans sa totalité) pour le fine-tuning.
- Commencez d’abord par la **feature importance globale**, moins complexe, avant de passer à la locale.
- Comparez plusieurs méthodes de feature importance globale et analysez leurs points de convergence et de divergence. Vous pouvez comparer a minima la **Permutation Importance** de sklearn avec le **Beeswarm Plot** du package SHAP. Si votre modèle optimisé est à base d’arbre, vous pouvez également inclure sa feature importance native dans la comparaison.
- Si vous utilisez un modèle à base d’arbre, privilégiez l’utilisation du `TreeExplainer` du package SHAP. Sinon, vous pouvez utiliser le `KernelExplainer`, plus généraliste.
- Assurez-vous de bien comprendre le sens des **Shapley values** en utilisant la fonction `shap.plots.scatter()` et son argument `color`.
- Pour la feature importance locale, utilisez le **Waterfall Plot**. Choisissez quelques exemples issus des 2 classes.

### Points de vigilance
- Afin d’éviter des allers-retours peu pertinents dans votre démarche, commencez d’abord par la partie **fine-tuning** avant de passer à la partie interprétation.
- Évitez les autres packages de feature importance locale comme **LIME**. Leur fiabilité est inférieure à celle de SHAP.
- Bien comprendre le sens des Shapley values avant de vous précipiter vers leur interprétation. Vous pouvez vous référer au chapitre de cours dans la section Ressources.

### Ressources
- [Donnez de la transparence à votre modèle supervisé](https://openclassrooms.edu/fr/courses/8431846-maitrisez-lapprentissage-supervise/8501746-donnez-de-la-transparence-a-votre-modele-supervise)