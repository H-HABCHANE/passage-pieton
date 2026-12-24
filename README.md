# Passage piéton · Prédiction de franchissement sous occlusion

[English](README.en.md) · [Démo autonome](demo.html) · [Résultats détaillés](results/transfer.md) · [Mire A4](docs/mire.svg)

Un piéton disparaît derrière un bus. Son mouvement permet-il encore de prévoir s’il atteindra une ligne dans la seconde suivante ?

Sur **384 scènes simulées**, cinq modèles comparent la position, le contexte visuel et la mémoire temporelle. Une deuxième expérience applique le modèle de position, sans réentraînement, à **61 trajectoires annotées** du jeu ETH. L’application Streamlit permet aussi d’étudier ses propres clips filmés avec une caméra fixe.

## Résultat principal

À 6 m, le seul sens de marche sépare les 22 franchissements des 39 autres trajectoires. Une AUC de 1 sur cet échantillon dit donc peu de choses sur la qualité du modèle. En décalant la ligne virtuelle à 7 m, on obtient une AUC de 0,999, mais le modèle ne retrouve que **5 des 16 franchissements** au seuil de 50 % sans masque. L’extrapolation à vitesse constante fait seulement deux erreurs au total.

![Nombre d’erreurs du modèle de position et de l’extrapolation à vitesse constante à la ligne virtuelle de 7 mètres](results/transfer.png)

Les deux lignes portent sur les mêmes personnes. La deuxième ligne constitue un test exploratoire hors de la plage de distances d’entraînement. Les trajectoires proviennent des [annotations ETH Walking Pedestrians diffusées par OpenTraj](https://github.com/crowdbotp/OpenTraj/tree/master/datasets/ETH/seq_eth). Ces mesures évaluent le mouvement à partir de positions connues. Elles ne mesurent ni la détection sur les vidéos d’origine ni l’intention de traverser une rue.

## Essayer le projet

**Sans installation**, télécharger [demo.html](demo.html), l’ouvrir dans un navigateur et choisir une durée de masque. Le lien « Étude ETH » affiche les passages retrouvés et les erreurs. Les scores sont précalculés.

**Pour analyser une vidéo**, depuis la racine du dépôt sous Linux avec Python 3.14 et Make, utiliser les commandes suivantes. L’installation sert uniquement à préparer un nouvel environnement.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make app
```

Ouvrir l’adresse locale affichée par Streamlit. Le serveur écoute sur la machine locale. Le clip de démonstration et les vues de mire synthétiques sont disponibles sans caméra.

1. **Calibrer la caméra** permet d’imprimer la [mire](docs/mire.svg) en A4 paysage à taille réelle. Mesurer une case, garder la mire plane et conserver zoom, mise au point et résolution. Importer des photos ou utiliser la webcam. Varier les inclinaisons, les distances et la position dans le champ. Il faut au moins huit vues distinctes avec les 9 × 6 coins internes visibles. Observer les erreurs par vue et exporter le profil JSON. Le profil de démonstration est réservé au test.
2. **Analyser un clip** accepte une vidéo à cadence constante de 5 à 240 images/s, de 100 Mo maximum. Filmer une personne volontaire marchant de profil dans un espace dégagé, avec une caméra immobile. Garder la première image sans personne puis une marche entièrement visible pendant au moins 2,6 secondes à partir de l’instant choisi. Importer le profil JSON de la même caméra pour corriger la distorsion, si disponible. Une différence de résolution bloque la correction.
3. **Vérifier la mesure** en plaçant la ligne verticale et en choisissant le sens. Inspecter les huit cadres turquoise. Le changement de fond extrait une silhouette par image. Une ombre, un passant supplémentaire ou une caméra mobile peuvent invalider la mesure. L’échelle rapproche la hauteur médiane des quatre premières silhouettes de 47 pixels. Elle ne mesure pas une distance physique.
4. **Annoter** les cinq images suivantes avant de consulter les scores. Le centre doit atteindre la ligne au moins une fois dans le sens choisi. Écarter les cas incertains et consigner les clips rejetés séparément. Les trois masques retirent les dernières positions après la segmentation. Ils ne simulent pas la détection sous une véritable occlusion.
5. **Mes essais** compare les résultats par masque à la simulation. Une AUC nécessite les deux classes. Conserver un fichier indépendant par essai et séparer les participants ou les sessions avant de régler le seuil. Deux extractions d’un même tournage ne sont pas indépendantes. Si le fichier est identique, la nouvelle mesure remplace la précédente. Le CSV conserve les seuils, le sens, la ligne, le début et les empreintes du fichier et du profil. Exporter le CSV avant de fermer la session. Il ne contient aucune image.

Les vidéos passent par un dossier temporaire supprimé après décodage. Les images en mémoire restent dans la session. Le dossier `local/` est ignoré par Git pour les captures et profils personnels. La validation matérielle et les essais sur des séquences routières brutes restent à réaliser.

## Reproduire les mesures

| Commande | Fonction |
|---|---|
| `make tests example` | Tests Python et inférence sur une scène de contrôle |
| `node tests/demo.cjs` | Vérification des interactions de la page autonome avec un DOM simulé |
| `make eth` | Téléchargement des annotations publiques, vérification de leur empreinte, calcul du rapport et reconstruction de la démo |
| `make report` | Même calcul hors ligne après mise en cache de la source dans `.cache/eth.txt` |
| `make app` | Application locale Streamlit |

Le [protocole détaillé](README.en.md#trajectory-protocol) explique la sélection, l’interpolation, le changement d’échelle et les deux références. Les [mesures JSON](results/transfer.json) conservent les empreintes des données numériques et des coefficients. Le rapport ETH part des positions de référence dans les deux domaines. Le tableau ci-dessous part de détections YOLO sur les dessins, d’où les petits écarts de score.

## Expérience initiale sur images simulées

**Expérience sur données synthétiques.** Le modèle reçoit huit images à 5 Hz. Il prédit si le centre du piéton atteindra le bord de la chaussée au cours des cinq images suivantes. Cet événement observable sert d'indicateur de traversée. L'expérience ne mesure aucune intention psychologique.

**[Ouvrir la démo autonome](demo.html)** après téléchargement. Commencer par la scène 16, avec quatre images masquées. Les modèles temporels avec texte hésitent autour du seuil de 50 %. Comparer leurs scores, révéler la suite, puis retirer le bus. La scène 02 montre un faux positif du réseau récurrent dans les mêmes conditions.

![Séquence simulée et comparaison des modèles sur les deux scénarios](results/ablation.png)

### Ce que montre l’expérience

Les 384 trajectoires de test, dont 200 traversées, sont évaluées chacune trois fois. Une même scène conserve sa trajectoire et sa cible quand la durée d'occultation change. Les 1 152 prédictions par méthode correspondent donc à **384 cas indépendants**.

| AUC-ROC sur le test | Sans masque | 0,4 s | 0,8 s |
|---|---:|---:|---:|
| Position sur la dernière image | 0,725 | 0,500 | 0,500 |
| Dernière image et description | 0,805 | 0,500 | 0,500 |
| Historique des positions | 0,897 | 0,889 | 0,880 |
| Historique et descriptions | **0,957** | **0,947** | **0,943** |
| Graphe temporel et GRU | 0,953 | 0,943 | 0,939 |

- **L'historique reste utile quand la dernière image est masquée.** Le modèle instantané ne reçoit alors aucune position. L'alignement image-texte nécessite une détection, donc le feu visible à lui seul est également ignoré. Une prédiction constante explique l'AUC de 0,5 de ces deux références.
- **L'effet du contexte dépend des hypothèses.** À 0,8 s, les descriptions apportent +0,062 d'AUC à l'historique, avec un intervalle à 95 % de [+0,036 à +0,092]. Dans le [contrôle négatif](results/stress.csv), la vitesse future ne dépend plus du feu ou de l'orientation. Sur les mêmes images et sans réentraînement, l'AUC passe de 0,943 pour les seules positions à 0,875 avec les descriptions. La différence devient négative (−0,068, intervalle [−0,094 à −0,044]). Le modèle a appris une corrélation imposée par le simulateur.
- **Le GRU n'apporte pas de gain établi.** À 0,8 s, son écart d'AUC face à la régression avec historique et descriptions est de −0,003, intervalle [−0,010 à +0,003]. Les deux retrouvent 171 des 200 traversées au seuil de 0,5. La régression est ici la solution la plus simple à retenir.

Les intervalles sont les percentiles 2,5 et 97,5 de 2 000 rééchantillonnages appariés des scènes de test, modèles fixés. Ils ne mesurent ni la variabilité liée au réentraînement ni l'incertitude d'un transfert sur route. Les résultats sont arrondis indépendamment des écarts.

### Protocole reproductible

1. **Scènes.** Une caméra fixe de 128 × 128 pixels cadre un trottoir, un feu et un passage piéton. À l'instant de décision, la distance au bord vaut entre 5 et 18 pixels. La vitesse observée, l'accélération, les apparences et le bruit futur varient. Un bus opaque masque les 0, 2 ou 4 dernières images. Le bus est un masque fixe pendant cette période. Le simulateur place la limite à x = 82 pixels.
2. **Cible.** Au pas suivant, le piéton passe de sa vitesse actuelle à une vitesse future bruitée. Celle-ci dépend de la vitesse observée, de la couleur du feu et de l'orientation. Le paramètre context=0 du [simulateur](scenes.py) retire les deux derniers effets tout en conservant les mêmes tirages et le même passé. La cible vaut 1 dès qu'une position future atteint la limite dans la seconde.
3. **Séparation.** Les flux indépendants 81 et 82 servent au détecteur (384 images d'entraînement, 96 de validation, dont un sixième sans piéton visible). Les flux 71 et 72 servent à l'alignement image-texte (1 536 et 384 exemples). Les flux 1, 2 et 3 fournissent 768, 192 et 384 trajectoires pour l'entraînement, la validation et le test de la prédiction. Les variantes d'une trajectoire restent ensemble. Le flux 4 sert aux exemples en ligne de commande.
4. **Détection.** YOLOv8n à une classe, entraîné de zéro pendant 16 époques sur CPU. Une seule personne possible, donc seule la boîte de confiance maximale est conservée à partir de 0,25. Sur 3 072 images de test visibles, toutes les détections ont une intersection sur union d'au moins 0,5. Aucune des 384 images distinctes avec bus ne déclenche de détection. Ces chiffres reflètent la simplicité du rendu.
5. **Vision et langage.** Le petit double encodeur supervisé associe deux régions RGB (tête et haut du torse, feu fixe) à quatre légendes françaises construites avec gauche/droite et rouge/vert. Un CNN encode l'image. Une moyenne de plongements de mots appris encode les textes. Les probabilités des légendes viennent des similarités cosinus multipliées par 12 et normalisées par softmax. L'entraînement utilise des boîtes annotées légèrement décalées. L'inférence utilise les boîtes de YOLO. Les quatre légendes sont reconnues sans erreur sur les détections de test. Le vocabulaire est fermé et ce modèle ne génère pas de texte. Un classifieur d'attributs pourrait suffire. Le protocole ne démontre aucun bénéfice intrinsèque du langage.
6. **Graphe.** [graph.py](graph.py) représente un graphe fixe par les attributs de ses arêtes. Le bord transmet la distance et l'orientation, le feu transmet sa couleur et la détection précédente transmet la vitesse et l'intervalle écoulé. Des perceptrons par type d'arête envoient des messages au nœud piéton. Leur somme, la présence et l'ancienneté de la dernière mesure alimentent un GRU à 24 unités. Les messages sont masqués quand la personne disparaît. Il n'y a pas d'association entre plusieurs personnes.
7. **Comparaisons.** Les quatre références sont des régressions logistiques standardisées. Les modèles temporels estiment la vitesse par moindres carrés et extrapolent la distance actuelle à partir de la dernière détection. Les modèles avec texte utilisent les probabilités marginales d'orientation et de couleur. La validation sélectionne la régularisation et la meilleure époque de chaque GRU par perte logarithmique. Le score neuronal est la moyenne des probabilités de trois entraînements (graines 11, 29 et 47).

### Exécution locale

Les poids et observations sont inclus. La démo fonctionne hors ligne avec un navigateur et aucune installation. Pour le code, la configuration testée est Python 3.14 sous Linux, PyTorch sur CPU. Les commandes suivantes s'exécutent depuis la racine du projet.

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pytest -q
python3 predict.py --scene 5 --masque 4
```

| Commande | Effet |
|---|---|
| `make example` | Inférence complète sur une scène nouvelle, de YOLO au score |
| `make demo` | Reconstruction de la démo à partir des mesures sauvegardées |
| `make fit` | Réentraînement des prédicteurs, contrôle négatif, graphique et démo |
| `make perception` | Nouvelle extraction depuis les pixels, puis exécution de `make fit` |
| `make full` | Recalcul intégral, y compris les poids de YOLO et du double encodeur |
| `node tests/demo.cjs` | Contrôle des interactions de la démo dans un DOM simulé |

Les commandes d'entraînement remplacent les sorties correspondantes. Après réentraînement, relancer `make report` pour actualiser le comparatif de trajectoires. Les tests vérifient notamment l'absence de fuite du futur, les masques, la gestion des détections manquantes, le calcul des intervalles et la reproduction d'une prédiction à partir des poids. Sur une autre machine, de légères variations numériques sont possibles. La commande `python3 predict.py --dossier chemin` accepte huit PNG consécutifs de la même caméra simulée, rangés par nom.

### Données d'audit

- [Scores complets](results/metrics.csv) avec AUC-ROC, précision moyenne (AP), F1, rappel au seuil 0,5 et score de Brier.
- [Prédictions individuelles](results/predictions.csv) et [intervalles des écarts d'AUC](results/summary.json), chaque triplet indiquant l'écart, la borne basse et la borne haute.
- [Courbes YOLO](results/detector.csv), [validation du modèle image-texte](results/alignment.json) et [observations issues des pixels](results/observations.npz). Le neuvième enregistrement par trajectoire est la vue masquée commune aux instants occultés. Il ne contient aucune image future.

## Limites et prolongement

L'objectif est de tester une méthode de comparaison contrôlée sur des dessins. Cette expérience graphique ne comporte ni occlusions partielles progressives ni mouvement de caméra. Elle ne valide aucun usage de sécurité. Une extension sur vidéos annotées demanderait de séparer les vidéos avant de créer les fenêtres, d'estimer la géométrie de la scène, de suivre les identités et de comparer la classification directe d'attributs à un modèle vision-langage préentraîné. Il faudrait analyser le rappel selon le niveau d'occlusion et le délai avant traversée.

Prototype réalisé avec l'aide d'un assistant IA. Le détecteur utilise Ultralytics YOLOv8n. La notice de cette dépendance figure dans [THIRD_PARTY](THIRD_PARTY/Ultralytics-LICENSE.txt).
