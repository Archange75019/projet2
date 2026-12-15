# Soutenance TechNova : questions et réponses du jury

Fiche de préparation. Reformulez les réponses avec vos mots : un jury repère vite une réponse apprise.

## Données et préparation

**Comment avez-vous réuni les trois fichiers ?**
Par une jointure `inner` un-à-un sur l’identifiant employé, après avoir extrait le numéro de `eval_number`. Les trois fichiers contiennent les mêmes 1 470 employés, sans doublon. `validate="one_to_one"` déclencherait une erreur si un doublon apparaissait.

**Qu’avez-vous fait des variables très corrélées ?**
J’ai examiné les paires à 0,8 ou plus en Pearson ou en Spearman. J’ai retiré le niveau hiérarchique (0,95 avec le revenu) et transformé les compteurs d’ancienneté en ratios. La décision ne regarde jamais la cible.

**Pourquoi Spearman en plus de Pearson ?**
Pearson mesure une relation linéaire, Spearman une relation monotone. Pour les compteurs d’ancienneté, on passe d’environ 0,76 à 0,85.

**Quel encodage, et pourquoi ?**
Ordinal pour la fréquence de déplacement, qui a un ordre naturel. One-hot avec `drop='first'` pour les heures supplémentaires, le poste et le domaine d’étude.

**Comment évitez-vous les fuites de données ?**
L’encodage, la standardisation et SMOTE sont dans un pipeline, ajusté sur les seuls plis d’apprentissage. Les nouvelles variables sont calculées ligne par ligne, sans statistique globale.

## Modèles et évaluation

**Pourquoi ne pas utiliser l’accuracy ?**
Avec 16 % de départs, prédire que personne ne part donne 84 % d’accuracy et ne détecte aucun départ.

**Pourquoi l’average precision plutôt que la ROC AUC ?**
Elle résume la courbe précision-rappel et se concentre sur la classe rare. Un modèle sans information obtient environ 0,16, alors que la ROC AUC peut paraître flatteuse.

**Comment avez-vous validé vos choix ?**
Séparation stratifiée 70/30, puis validation croisée stratifiée à 5 plis répétée 3 fois sur l’apprentissage. Une réserve : le jeu de test a été consulté plusieurs fois au fil du projet, ses scores sont donc un peu optimistes.

**Qu’est-ce que SMOTE ?**
Une technique qui crée des exemples synthétiques de la classe rare, par interpolation entre voisins. Elle s’applique uniquement à l’apprentissage et gonfle les probabilités, d’où la calibration.

**Votre forêt aléatoire surapprend-elle ?**
Oui. À l’étape 4, l’average precision vaut 0,96 en apprentissage contre 0,47 en test. Après réglage : 0,88 contre 0,45. Le surapprentissage diminue sans disparaître, et le test ne s’améliore pas.

**Comment avez-vous réglé les hyperparamètres ?**
Recherche aléatoire : 25 configurations sur 2 700, en validation croisée à 5 plis. Le score passe de 0,621 à 0,618 : aucun gain. Je pense que la limite vient surtout des données, mais je n’ai pas testé toutes les configurations.

**Pourquoi proposer la régression logistique ?**
En validation croisée, elle fait au moins aussi bien que la forêt (0,64 contre 0,62, écart-type d’environ 0,07, donc pas de différence nette). Elle est plus simple à expliquer. Sur le test, son coût est de 88 contre 127 pour la forêt réglée.

## Décision métier

**Pourquoi un seuil à 33 % et pas 50 % ?**
Un départ raté est supposé coûter deux fausses alertes. Avec des probabilités calibrées, le seuil optimal est 1 / (1 + 2), soit 0,33.

**À quoi sert la calibration ?**
À faire correspondre les probabilités annoncées aux fréquences observées. Pour la forêt, le score moyen passe de 0,26 à 0,16, le taux réel de départs.

**D’où vient le ratio de 2 ?**
C’est une hypothèse, à valider avec les RH. Avec la régression logistique, un ratio de 3 signale 92 personnes et un ratio de 5 en signale 134, contre 60 avec un ratio de 2.

**Que vaut le modèle concrètement ?**
Sur 441 employés de test, il en signale 60, dont 38 partent réellement (précision 63 %). Il détecte 38 départs sur 71 (rappel 54 %) et en manque 33.

## Interprétation et éthique

**Quels facteurs ressortent ?**
Les heures supplémentaires et la faible participation au PEE dans les deux modèles. Ce sont des associations, pas des causes.

**Que signifie une valeur SHAP ?**
La contribution d’une variable à l’écart entre la prédiction d’un employé et la prédiction moyenne.

**Vos graphiques SHAP expliquent-ils le modèle proposé ?**
Non. SHAP porte sur la forêt aléatoire réglée, et sur son score avant calibration. La régression logistique est interprétée par ses coefficients.

**Pourquoi l’importance par permutation diverge-t-elle ?**
Elle mesure la perte de performance sur le test quand on mélange une variable. Des variables corrélées peuvent se compenser, et le bruit est fort avec 71 départs. Ce sont des explications probables, que je n’ai pas testées.

**Votre modèle est-il équitable ?**
Je ne peux pas l’affirmer. Âge, genre et statut marital sont exclus, mais d’autres variables peuvent les refléter. Le rappel est de 62 % chez les femmes, 49 % chez les hommes et 17 % chez les 46 ans et plus (2 départs sur 12). Les effectifs sont trop faibles pour conclure.

**Peut-on le mettre en production ?**
Pas en l’état. Je propose un pilote avec décision humaine, après validation juridique (RGPD, règlement européen sur l’IA, CSE), puis un suivi des performances, de la calibration et des écarts entre groupes.

## Si on vous demande

**Que feriez-vous avec plus de temps ?**
Valider sur des données d’une autre période, régler aussi la régression logistique, et ajouter des informations comme l’évolution de la satisfaction dans le temps.

**Vous ne savez pas répondre ?**
Dites ce que vous savez, ce que vous n’avez pas testé, et comment vous le vérifieriez.