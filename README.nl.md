# Voorspelling en anomaliedetectie met LSTM

[English](README.md) · [Français](README.fr.md) · **Nederlands** · [Tiếng Việt](README.vi.md)

Deze repository hoort bij [Nguyen, Tran, Thomassey en Hamad (2021)](https://doi.org/10.1016/j.ijinfomgt.2020.102282). De anomaliedetectie gebruikt vijf onderling afhankelijke tijdreeksen. Bij voorspellingen voor NASA C-MAPSS FD001 wordt per motor gevalideerd. De particuliere verkoopgegevens vallen buiten deze benchmark.

[LSTM-auto-encoder en eenklasse-SVM](Anomaly_detection/LSTM_Autoencorder.ipynb) · [Colab](https://colab.research.google.com/github/kimphuctran/Forecasting_Anomaly_Detection_Auto_LSTM/blob/master/Anomaly_detection/LSTM_Autoencorder.ipynb)

[NASA FD001 · Resterende levensduur](Time_Series_Prediction/Lstm.ipynb) · [Colab](https://colab.research.google.com/github/kimphuctran/Forecasting_Anomaly_Detection_Auto_LSTM/blob/master/Time_Series_Prediction/Lstm.ipynb)

## Resultatendashboard

Download of kloon de repository en open het [dashboard](docs/results-dashboard.html) in een browser. Het werkt offline. Kies **Nederlands** in het menu bovenaan.

![Resultatendashboard](docs/images/interface.webp)

Deze bestaande figuur toont anomalieën die op vijf kanalen zijn gesimuleerd en de resultaten voor de resterende levensduur bij NASA FD001. De taken en validatieomstandigheden verschillen en zijn daardoor niet rechtstreeks vergelijkbaar.

## Multivariate anomaliedetectie

De [generator](bench/signals.py) maakt 10.000 waarnemingen per startwaarde. Van index 8000 tot en met 8499 oscilleren vraag, bestellingen en zendingen. Voorraad en vertraging blijven normaal. Elk van de vijf uitvoeringen (1234–1238) levert 2.991 beslissingen. De anomalie is de positieve klasse. De tabel toont de gemiddelden en voor beide F1-scores de steekproefstandaardafwijking.

| Residuen van het gezamenlijke LSTM-model | Precisie | Sensitiviteit | F1 voor anomalieën | Macro-F1 | Nauwkeurigheid |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eenklasse-SVM | 0.9628 | 0.9884 | 0.9754 ± 0.0064 | 0.9852 ± 0.0039 | 0.9916 |
| Reconstructie-MSE | 0.9635 | 0.9112 | 0.9360 ± 0.0069 | 0.9618 ± 0.0040 | 0.9792 |

De gemiddelde detectievertraging bedraagt 3,8 meetpunten voor de SVM en 8,8 voor de reconstructiefout. Bij startwaarde 1234 detecteerde de SVM 492 van de 500 afwijkende tijdstippen en gaf 16 valse alarmen. Dit betreft de gesimuleerde gebeurtenis.

[Signalen](results/simulated_signals.csv.gz) · [14.955 beslissingen](results/anomaly_predictions.csv) · [Drempels en meetwaarden](results/anomaly.json)

## Gepaarde proeven

Per startwaarde blijven de SVM en drempel vast voor zes nieuwe reeksen met dezelfde ruis. Alle vijf ingrepen beginnen op hetzelfde willekeurige tijdstip. De normale controle geeft 0,522% foutpositieven.

| Ingreep | Precisie | Sensitiviteit | F1 voor anomalieën |
| --- | ---: | ---: | ---: |
| Oscillatie op drie kanalen | 0.9522 | 0.9844 | 0.9680 |
| Oscillatie met halve amplitude | 0.9206 | 0.4004 | 0.5567 |
| Verschuiving van voorraad en vertraging | 0.9511 | 0.9928 | 0.9715 |
| Alleen verschuiving in de vertraging | 0.9516 | 0.9944 | 0.9725 |
| Omgekeerd verband tussen bestellingen en zendingen | 0.9550 | 0.7884 | 0.8623 |

[Resultaten per scenario](results/simulation.json)

Voor de nieuwe startwaarden 2400–2404 is elke detector opnieuw getraind. De eerste vijf rijen tonen de gemiddelde F1 per tijdstip en de laatste rij het percentage foutpositieven.

| Scenario | Eenklasse-SVM | Seizoensmodel | Hybride |
| --- | ---: | ---: | ---: |
| Oscillatie op drie kanalen | 0.9401 | 0.9739 | 0.9488 |
| Oscillatie met halve amplitude | 0.5392 | 0.5394 | 0.6325 |
| Verschuiving van voorraad en vertraging | 0.9435 | 0.9750 | 0.9497 |
| Alleen verschuiving in de vertraging | 0.9451 | 0.9753 | 0.9495 |
| Omgekeerd verband tussen bestellingen en zendingen | 0.8546 | 0.3296 | 0.8414 |
| Normale controle, percentage foutpositieven | 1.785% | 0.548% | 1.511% |

[Meetwaarden per startwaarde](results/periodic.json) · [89.730 beslissingen](results/periodic_predictions.csv.gz)

## Resultaten voor uitlegbaarheid (XAI)

De LSTM–SVM telt de getekende bijdragen van residuen per kanaal en tijdstip op. De additieve relatiedetector beoordeelt vijf metingen en tien vertraagde relaties afzonderlijk. Voor de startwaarden 3400–3404 geeft Top-1 het aandeel echte alarmen waarbij een veranderd kanaal bovenaan staat. De gezamenlijke maat deelt hetzelfde aantal door alle afwijkende tijdstippen, ook de gemiste. De scores beschrijven de beslissing van de detector zonder causaliteit vast te stellen.

| Gebeurtenis | LSTM–SVM F1 | Top-1 | Gezamenlijk | F1 voor relaties | Top-1 | Gezamenlijk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Oscillatie op drie kanalen | 95.75% | 90.16% | 88.84% | 92.44% | 100.00% | 99.00% |
| Oscillatie met halve amplitude | 50.84% | 83.42% | 30.64% | 91.40% | 100.00% | 95.56% |
| Verschuiving van voorraad en vertraging | 95.62% | 60.51% | 59.60% | 92.85% | 100.00% | 99.72% |
| Alleen verschuiving in de vertraging | 96.12% | 74.10% | 73.76% | 92.74% | 100.00% | 99.44% |
| Omgekeerde afhankelijkheid | 85.78% | 55.75% | 44.92% | 79.63% | 100.00% | 73.48% |

[XAI-handleiding](XAI.md) · [Individuele beslissing](XAI.md#reproduce-the-audit) · [Vergelijkingen](XAI.md#recorded-outputs) · [Audit](results/xai.json) · [Alarmen](results/xai_holdout.csv.gz) · [Voorbeelden](results/xai_examples.json)

![XAI](results/xai.png)

## Resterende levensduur op FD001

De 100 trainingsmotoren zijn verdeeld in vijf groepen, telkens 80 motoren voor training en 20 voor validatie. De gemiddelde validatie-RMSE bepaalt vóór de test de keuze voor het trendmodel. De laatste waarneming van alle 100 testmotoren wordt in cycli beoordeeld tegen de werkelijke waarden zonder bovengrens. De RMSE daalt met 34,55% ten opzichte van het basismodel, maar blijft boven de historische waarde van 9,71. De protocollen verschillen.

| LSTM-kenmerken | Validatie-RMSE met bovengrens | Test-RMSE, 100 motoren | Test-MAE, 100 motoren | RMSE, 63 met ≥120 cycli | RMSE, 37 met <120 cycli |
| --- | ---: | ---: | ---: | ---: | ---: |
| Basis | 15.170 | 17.287 | 12.776 | 16.940 | 17.861 |
| Context | 7.538 | 11.625 | 8.185 | 7.334 | 16.543 |
| Trend | 7.255 | 11.314 | 7.819 | 7.149 | 16.091 |

[Voorspellingen](results/rul_predictions.csv) · [Validatie en meetwaarden](results/rul.json)

![NASA C-MAPSS FD001](results/benchmark.png)

## Resultaten reproduceren

Gebruik vanuit de hoofdmap Python 3.11 of 3.12 op CPU. Notebooks en opdrachtregel gebruiken dezelfde modules. In het anomalienotebook laadt `RETRAIN = False` de opgeslagen resultaten. Met `RETRAIN = True` worden de experimenten herhaald en met `RETRAIN_XAI = True` wordt de verklaringsaudit opnieuw uitgevoerd.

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

Koppel de 50.000 geëxporteerde rijen aan voorspellingen via `seed` en `index`. Maak vensters van 10 × 5 pas na de tijdsindeling, zonder blokgrenzen te overschrijden. Beoordeel elk alarm op het eindpunt van het venster. Een drempel op het 99,5e percentiel garandeert geen vast percentage bij drift of tijdsafhankelijkheid.

| Ruwe indices inclusief grenzen | Rol | Vensters |
| --- | --- | ---: |
| 0–4999 | Normalisatie, auto-encoder, residucovariantie en SVM | 4,991 |
| 5000–5999 | Tijdperk met laagste reconstructie-MSE | 991 |
| 6000–6999 | Kalibratie op normale scores | 991 |
| 7000–9999 | Evaluatie van vastgelegde detectoren | 2,991 |

[Vastgelegde FD001-spiegel](https://github.com/jiaxiang-cheng/PyTorch-LSTM-for-RUL-Prediction/tree/7fe94452c27843f6a7bd1f794dcfb12bfd9d92de/CMAPSSData) · [NASA C-MAPSS](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

De downloader controleert SHA-256-controlesommen. Plaats bij handmatige installatie `train_FD001.txt`, `test_FD001.txt` en `RUL_FD001.txt` in `data/` en sla `bench.fd001` over. De nummering van motoren begint in het testbestand opnieuw. Koppel beide bestanden niet op motornummer.

[Volledig protocol in het Engels](README.md)

## Bronnen

H. D. Nguyen, K. P. Tran, S. Thomassey and M. Hamad (2021). [Forecasting and anomaly detection approaches using LSTM and LSTM Autoencoder techniques with the applications in supply chain management](https://doi.org/10.1016/j.ijinfomgt.2020.102282). *International Journal of Information Management*, 57, 102282.

A. Saxena and K. Goebel (2008). *Turbofan Engine Degradation Simulation Data Set*. NASA Ames Prognostics Data Repository, Moffett Field, CA.
