# Validation de la prédiction de franchissement

Modèle de position figé, seuil de 0,5. Une observation par personne et par condition. Le score de Brier mesure l’erreur quadratique des probabilités. Plus il est bas, mieux c’est.

| Série | Masque (s) | Positifs / total | AUC | Brier | FP | FN | Erreurs à vitesse constante | Erreurs par direction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| simulation | 0.0 | 200 / 384 | 0.896 | 0.129 | 32 | 32 | 69 | 154 |
| simulation | 0.4 | 200 / 384 | 0.891 | 0.131 | 36 | 34 | 70 | 156 |
| simulation | 0.8 | 200 / 384 | 0.886 | 0.135 | 36 | 36 | 67 | 154 |
| eth | 0.0 | 22 / 61 | 1.000 | 0.000 | 0 | 0 | 0 | 0 |
| eth | 0.4 | 22 / 61 | 1.000 | 0.000 | 0 | 0 | 0 | 0 |
| eth | 0.8 | 22 / 61 | 1.000 | 0.012 | 0 | 1 | 1 | 0 |
| eth_shift | 0.0 | 16 / 61 | 0.999 | 0.118 | 0 | 11 | 2 | 6 |
| eth_shift | 0.4 | 16 / 61 | 0.996 | 0.119 | 0 | 11 | 4 | 6 |
| eth_shift | 0.8 | 16 / 61 | 0.985 | 0.115 | 0 | 10 | 4 | 6 |

Les 2000 premières lignes [ETH](https://raw.githubusercontent.com/crowdbotp/OpenTraj/master/datasets/ETH/seq_eth/obsmat.txt) couvrent 93 identifiants. Le filtre retient 61 trajectoires.
Dans la série eth, la direction seule suffit à séparer les classes. La série eth_shift déplace la ligne de 6 à 7 m sur les mêmes fenêtres. Ce contrôle exploratoire sort de la plage de distances d’entraînement.

Les annotations remplacent la détection. Les masques sont artificiels. La ligne virtuelle ne représente pas un passage protégé réel. [Protocole et limites](../README.en.md).
