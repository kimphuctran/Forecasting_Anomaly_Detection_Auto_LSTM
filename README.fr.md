# Prévision et détection d’anomalies par LSTM

[English](README.md) · **Français** · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

Ce dépôt accompagne [Nguyen, Tran, Thomassey et Hamad (2021)](https://doi.org/10.1016/j.ijinfomgt.2020.102282). L’expérience de détection porte sur cinq séries interdépendantes. La prévision sur NASA C-MAPSS FD001 sépare les moteurs pour la validation. Le protocole exclut les données privées de vente au détail.

[Autoencodeur LSTM et SVM à une classe](Anomaly_detection/LSTM_Autoencorder.ipynb) · [Colab](https://colab.research.google.com/github/kimphuctran/Forecasting_Anomaly_Detection_Auto_LSTM/blob/master/Anomaly_detection/LSTM_Autoencorder.ipynb)

[NASA FD001 · Durée de vie résiduelle](Time_Series_Prediction/Lstm.ipynb) · [Colab](https://colab.research.google.com/github/kimphuctran/Forecasting_Anomaly_Detection_Auto_LSTM/blob/master/Time_Series_Prediction/Lstm.ipynb)

## Tableau de bord des résultats

Après avoir téléchargé ou cloné le dépôt, ouvrez le [tableau de bord](docs/results-dashboard.html) dans votre navigateur. Il fonctionne hors ligne. Sélectionnez **Français** dans le menu en haut de la page.

![Tableau de bord des résultats](docs/images/interface.webp)

La figure archivée présente des simulations d’anomalies sur cinq canaux et des résultats sur la durée de vie résiduelle pour NASA FD001. Les tâches et les périmètres de validation diffèrent, ce qui exclut une comparaison directe.

## Détection multivariée

Le [générateur](bench/signals.py) produit 10 000 observations par graine. Sur les indices 8000 à 8499, la demande, les commandes et les expéditions oscillent. Le stock et le délai restent normaux. Les cinq exécutions (1234–1238) fournissent chacune 2 991 décisions. La classe positive est l’anomalie. Le tableau indique les moyennes et les écarts-types d’échantillon des deux F1.

| Résidus du LSTM commun | Précision | Rappel | F1 des anomalies | Macro-F1 | Exactitude |
| --- | ---: | ---: | ---: | ---: | ---: |
| SVM à une classe | 0.9628 | 0.9884 | 0.9754 ± 0.0064 | 0.9852 ± 0.0039 | 0.9916 |
| EQM de reconstruction | 0.9635 | 0.9112 | 0.9360 ± 0.0069 | 0.9618 ± 0.0040 | 0.9792 |

Le délai moyen de détection est de 3,8 échantillons pour le SVM et de 8,8 pour l’erreur de reconstruction. Avec la graine 1234, le SVM a détecté 492 instants sur 500 et produit 16 fausses alertes. Ces chiffres concernent l’événement simulé.

[Signaux](results/simulated_signals.csv.gz) · [14 955 décisions](results/anomaly_predictions.csv) · [Seuils et mesures](results/anomaly.json)

## Essais appariés

Pour chacune des cinq graines, le SVM et le seuil restent fixes sur six nouvelles séries partageant le même bruit. Les cinq interventions commencent au même instant aléatoire. Le taux de faux positifs du témoin normal atteint 0,522 %.

| Intervention | Précision | Rappel | F1 des anomalies |
| --- | ---: | ---: | ---: |
| Oscillation sur trois canaux | 0.9522 | 0.9844 | 0.9680 |
| Oscillation à demi-amplitude | 0.9206 | 0.4004 | 0.5567 |
| Décalage du stock et du délai | 0.9511 | 0.9928 | 0.9715 |
| Décalage du délai seul | 0.9516 | 0.9944 | 0.9725 |
| Inversion de la relation entre commandes et expéditions | 0.9550 | 0.7884 | 0.8623 |

[Résultats par scénario](results/simulation.json)

Avec les nouvelles graines 2400–2404, chaque détecteur est réentraîné. Les cinq premières lignes donnent le F1 moyen par instant, la dernière le taux de faux positifs.

| Scénario | SVM à une classe | Saisonnier | Hybride |
| --- | ---: | ---: | ---: |
| Oscillation sur trois canaux | 0.9401 | 0.9739 | 0.9488 |
| Oscillation à demi-amplitude | 0.5392 | 0.5394 | 0.6325 |
| Décalage du stock et du délai | 0.9435 | 0.9750 | 0.9497 |
| Décalage du délai seul | 0.9451 | 0.9753 | 0.9495 |
| Inversion de la relation entre commandes et expéditions | 0.8546 | 0.3296 | 0.8414 |
| Témoin normal, taux de faux positifs | 1.785% | 0.548% | 1.511% |

[Mesures par graine](results/periodic.json) · [89 730 décisions](results/periodic_predictions.csv.gz)

## Résultats d’explicabilité (XAI)

Le LSTM–SVM somme les contributions signées des résidus par canal et par instant. Le détecteur additif des relations évalue séparément cinq mesures et dix relations décalées. Pour les graines 3400–3404, le Top-1 mesure la part des vraies alertes classant un canal modifié en tête. L’indicateur conjoint rapporte le même effectif à tous les instants anormaux, y compris les détections manquées. Ces scores décrivent la décision du détecteur sans en déduire une causalité.

| Événement | LSTM–SVM F1 | Top-1 | Conjoint | F1 des relations | Top-1 | Conjoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Oscillation sur trois canaux | 95.75% | 90.16% | 88.84% | 92.44% | 100.00% | 99.00% |
| Oscillation à demi-amplitude | 50.84% | 83.42% | 30.64% | 91.40% | 100.00% | 95.56% |
| Décalage du stock et du délai | 95.62% | 60.51% | 59.60% | 92.85% | 100.00% | 99.72% |
| Décalage du délai seul | 96.12% | 74.10% | 73.76% | 92.74% | 100.00% | 99.44% |
| Dépendance inversée | 85.78% | 55.75% | 44.92% | 79.63% | 100.00% | 73.48% |

[Guide XAI](XAI.md) · [Décision individuelle](XAI.md#reproduce-the-audit) · [Équations](XAI.md#recorded-outputs) · [Audit](results/xai.json) · [Alertes](results/xai_holdout.csv.gz) · [Exemples](results/xai_examples.json)

![XAI](results/xai.png)

## Durée de vie résiduelle sur FD001

Le protocole sépare les 100 moteurs d’apprentissage en cinq plis, avec 80 moteurs pour l’ajustement et 20 pour la validation. La RMSE moyenne de validation désigne le modèle de tendance avant l’ouverture du test. La dernière observation de chacun des 100 moteurs de test est évaluée en cycles, sur les valeurs réelles non plafonnées. La RMSE baisse de 34,55 % face au LSTM simple, mais reste au-dessus de la valeur historique de 9,71. Les protocoles diffèrent.

| Variables du LSTM | RMSE de validation plafonnée | RMSE test, 100 moteurs | MAE test, 100 moteurs | RMSE, 63 avec ≥120 cycles | RMSE, 37 avec <120 cycles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Simple | 15.170 | 17.287 | 12.776 | 16.940 | 17.861 |
| Contexte | 7.538 | 11.625 | 8.185 | 7.334 | 16.543 |
| Tendance | 7.255 | 11.314 | 7.819 | 7.149 | 16.091 |

[Prédictions](results/rul_predictions.csv) · [Validation et mesures](results/rul.json)

![NASA C-MAPSS FD001](results/benchmark.png)

## Reproduire les résultats

Exécutez les commandes depuis la racine du dépôt avec Python 3.11 ou 3.12 sur CPU. Les carnets et la ligne de commande partagent les mêmes modules. Dans le carnet d’anomalies, `RETRAIN = False` charge les résultats archivés. `RETRAIN = True` relance les expériences et `RETRAIN_XAI = True` régénère l’audit des explications.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m bench.anomaly --output runs
python -m bench.simulation --output runs --export
python -m bench.periodic --output runs
python -m bench.xai --output runs
python -m bench.xai_plot --results runs
python -m bench.fd001 --data data
python -m bench.rul --data data --output runs
python -m bench.figures --results runs
```

Les 50 000 lignes exportées se joignent aux prédictions par `seed` et `index`. Les fenêtres de 10 × 5 sont construites après la séparation chronologique, sans franchir les limites de bloc. Chaque alerte est évaluée à la fin de la fenêtre. Un seuil au quantile 99,5 % ne garantit pas un taux fixe sous dérive ou dépendance temporelle.

| Indices bruts inclus | Rôle | Fenêtres |
| --- | --- | ---: |
| 0–4999 | Normalisation, autoencodeur, covariance résiduelle et SVM | 4,991 |
| 5000–5999 | Choix de l’époque de plus faible EQM | 991 |
| 6000–6999 | Calibration sur les scores normaux | 991 |
| 7000–9999 | Évaluation des détecteurs figés | 2,991 |

[Miroir FD001 vérifié](https://github.com/jiaxiang-cheng/PyTorch-LSTM-for-RUL-Prediction/tree/7fe94452c27843f6a7bd1f794dcfb12bfd9d92de/CMAPSSData) · [NASA C-MAPSS](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

Le téléchargement contrôle les sommes SHA-256. Pour une installation manuelle, placez `train_FD001.txt`, `test_FD001.txt` et `RUL_FD001.txt` dans `data/`, puis omettez la commande `bench.fd001`. Les identifiants des moteurs recommencent dans le test. Ne reliez pas les deux fichiers par cet identifiant.

[Protocole détaillé en anglais](README.md)

## Références

H. D. Nguyen, K. P. Tran, S. Thomassey and M. Hamad (2021). [Forecasting and anomaly detection approaches using LSTM and LSTM Autoencoder techniques with the applications in supply chain management](https://doi.org/10.1016/j.ijinfomgt.2020.102282). *International Journal of Information Management*, 57, 102282.

A. Saxena and K. Goebel (2008). *Turbofan Engine Degradation Simulation Data Set*. NASA Ames Prognostics Data Repository, Moffett Field, CA.
