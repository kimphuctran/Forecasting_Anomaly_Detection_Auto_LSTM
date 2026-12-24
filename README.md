# LSTM forecasting and anomaly detection

**English** · [Français](README.fr.md) · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

This repository accompanies [Nguyen, Tran, Thomassey and Hamad (2021)](https://doi.org/10.1016/j.ijinfomgt.2020.102282). The anomaly experiment now models five interdependent time series. The forecasting experiment uses engine-level validation on NASA C-MAPSS FD001. The private retail data are outside this benchmark.

| Experiment | Notebook | Colab |
| --- | --- | --- |
| Multivariate anomalies | [LSTM autoencoder and one-class SVM](Anomaly_detection/LSTM_Autoencorder.ipynb) | [Run in Colab](https://colab.research.google.com/github/kimphuctran/Forecasting_Anomaly_Detection_Auto_LSTM/blob/master/Anomaly_detection/LSTM_Autoencorder.ipynb) |
| NASA C-MAPSS FD001 | [Remaining useful life](Time_Series_Prediction/Lstm.ipynb) | [Run in Colab](https://colab.research.google.com/github/kimphuctran/Forecasting_Anomaly_Detection_Auto_LSTM/blob/master/Time_Series_Prediction/Lstm.ipynb) |

[Explore the XAI results](#explainable-ai-by-design) · [Inspect a single decision](XAI.md#reproduce-the-audit)

## Results dashboard

[Open the offline dashboard](docs/results-dashboard.html) after cloning or downloading the repository. The report runs in a local browser without a server.

![Running results dashboard](docs/images/interface.webp)

The view presents the existing benchmark and explainable decision figures, with reference metrics from the corresponding experiment records. Synthetic anomaly results and NASA FD001 forecasting use different tasks and evaluation protocols.

## Benchmark results

### Multivariate anomaly detection

The reference event affects demand, orders and shipments for 500 consecutive timestamps. Inventory and delay continue normally. Each of five runs (seeds 1234–1238) contributes 2,991 scored endpoints. Entries are means across runs, with sample standard deviations for both F1 scores. Anomaly is the positive class.

| Score from joint LSTM residuals | Precision | Recall | Anomaly F1 | Macro-F1 | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| One-class SVM | 0.9628 | 0.9884 | 0.9754 ± 0.0064 | 0.9852 ± 0.0039 | 0.9916 |
| Reconstruction MSE | 0.9635 | 0.9112 | 0.9360 ± 0.0069 | 0.9618 ± 0.0040 | 0.9792 |

The SVM first signalled an average of 3.8 samples after onset, compared with 8.8 for the reconstruction error rule. For seed 1234 the SVM detected 492 of 500 anomalous timestamps and raised 16 false alarms. The result is specific to this simulated event. The five-channel experiment changes the data and the task, so its F1 cannot be compared directly with the paper's univariate score.

[Labelled five-channel data, CSV.gz](results/simulated_signals.csv.gz) · [14,955 endpoint scores and alarms](results/anomaly_predictions.csv) · [Thresholds, metrics and learning curves](results/anomaly.json)

### Paired stress tests

For each of the same five seeds, the fitted SVM and threshold stay fixed across six new test series. The series share a new noise realisation and the five interventions share a randomly chosen onset. The mean false positive rate on the matched normal control was 0.522%.

| Intervention | Precision | Recall | Anomaly F1 |
| --- | ---: | ---: | ---: |
| Three-channel oscillation | 0.9522 | 0.9844 | 0.9680 |
| Oscillation at half amplitude | 0.9206 | 0.4004 | 0.5567 |
| Inventory and delay shift | 0.9511 | 0.9928 | 0.9715 |
| Delay shift only | 0.9516 | 0.9944 | 0.9725 |
| Reversed link between orders and shipments | 0.9550 | 0.7884 | 0.8623 |

[Stress test results by scenario and seed](results/simulation.json)

### Comparison on five new seeds

Each detector was fitted again on seeds 2400–2404. The first five rows give mean pointwise anomaly F1. The final row gives the false positive rate on matched normal controls.

| Scenario | One-class SVM | Seasonal | Hybrid |
| --- | ---: | ---: | ---: |
| Three-channel oscillation | 0.9401 | 0.9739 | 0.9488 |
| Oscillation at half amplitude | 0.5392 | 0.5394 | 0.6325 |
| Inventory and delay shift | 0.9435 | 0.9750 | 0.9497 |
| Delay shift only | 0.9451 | 0.9753 | 0.9495 |
| Reversed link between orders and shipments | 0.8546 | 0.3296 | 0.8414 |
| Normal control, false positive rate | 1.785% | 0.548% | 1.511% |

The SVM detected changes in the lagged relationship between orders and shipments more reliably than the seasonal rule. All three struggled with weaker oscillations. Even the hybrid detected only 51.72% of anomalous timestamps in that scenario. These trials use new noise and onsets within the same simulation family.

[Per-seed metrics](results/periodic.json) · [Decisions and scores for 89,730 endpoints, CSV.gz](results/periodic_predictions.csv.gz)

### Explainable AI by design

The [explanation guide](XAI.md) shows how the scores are constructed and how to inspect an alarm. The LSTM–SVM now sums signed contributions from the reconstruction residuals by channel and timestamp. The additional **additive relation detector** scores five individual measurements and ten lagged relationships directly. It learns the normal patterns on training rows and sets its threshold on the calibration block. The two detectors make separate decisions.

On the reference event the LSTM–SVM detected 98.84% of anomalous timestamps. It both detected the anomaly and ranked a changed channel first at 90.56% of those 2,500 timestamps. Across all 284,145 scored endpoints in the four experiments, the largest absolute difference between the reconstructed score and its reference calculation was 1.67e-13. The original reference and comparison alarm decisions were unchanged.

#### Detection and localisation on additional seeds 3400–3404

Each entry is a mean over five seeds. **Top-1** is the fraction of true alarms whose largest signed channel contribution belongs to a changed variable. **Joint** divides the same count by all anomalous timestamps, including missed detections. In the dependence experiment only the shipment loading changes. A related channel can also contribute strongly. These rankings describe the detector's evidence and cannot establish causation.

| Event | LSTM–SVM F1 | Top-1 | Joint | Relation F1 | Top-1 | Joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three-channel oscillation | 95.75% | 90.16% | 88.84% | 92.44% | 100.00% | 99.00% |
| Oscillation at half amplitude | 50.84% | 83.42% | 30.64% | 91.40% | 100.00% | 95.56% |
| Inventory and delay shift | 95.62% | 60.51% | 59.60% | 92.85% | 100.00% | 99.72% |
| Delay shift only | 96.12% | 74.10% | 73.76% | 92.74% | 100.00% | 99.44% |
| Reversed dependence | 85.78% | 55.75% | 44.92% | 79.63% | 100.00% | 73.48% |

The relation detector achieved higher F1 on weak oscillations. For reversed dependence, the LSTM–SVM signalled after 3.8 samples on average, compared with 16.4 for the relation detector. In this last scenario, the relation detector ranked shipments first on every one of its 1,837 true alarms. It missed 663 of 2,500 anomalous timestamps. The 100% conditional ranking result therefore corresponds to 73.48% joint success. The largest individual term involved orders and shipments in 1,699 cases and demand and shipments in the other 138.

The false positive rate on paired normal controls was 1.14% for the LSTM–SVM and 1.62% for the relation detector. The relation detector averages up to 40 observations and assumes stable seasonal alignment. Its longer history can delay detection and prolong alarms. The two approaches differ in their scoring rules, features and time horizons. These new runs use the same synthetic process.

![Residual and lagged relationship contributions at two alarms in seed 3400](results/xai.png)

[Full audit](results/xai.json) · [Holdout alarms, CSV.gz](results/xai_holdout.csv.gz) · [Time-by-channel examples](results/xai_examples.json) · [All four alarm files and equations](XAI.md#recorded-outputs)

### FD001 remaining useful life

The **trend** model was selected by mean validation RMSE before test scoring. The test columns give errors in cycles at each engine's final observation. The rightmost columns separate the two history-length groups for comparison with the archive.

| LSTM features | Validation RMSE, capped | Test RMSE, all 100 | Test MAE, all 100 | RMSE, 63 with ≥120 cycles | RMSE, 37 with <120 cycles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain | 15.170 | 17.287 | 12.776 | 16.940 | 17.861 |
| Context | 7.538 | 11.625 | 8.185 | 7.334 | 16.543 |
| Trend | 7.255 | 11.314 | 7.819 | 7.149 | 16.091 |

The trend LSTM reduced all-engine RMSE by 34.55% relative to the plain LSTM in this run. Its RMSE was 7.149 cycles for the 63 longer histories and 16.091 for the other 37. The all-engine result of 11.314 cycles remains above the historical 9.71. The comparison with the paper is descriptive because the protocols differ.

[Predictions for all engines](results/rul_predictions.csv) · [Data hashes, validation folds, epochs and metrics](results/rul.json)

![Five simulated indices and joint detector score, dependence reversal in a paired stress test, and observed versus predicted remaining life on FD001](results/benchmark.png)

The recorded runs used Python 3.12.16 on CPU, PyTorch 2.15.0+cpu, NumPy 2.3.5 and scikit-learn 1.8.0. Training can vary slightly across builds and processors. The tests recompute the headline scores from the prediction files in this repository.

## Run locally

Use Python 3.11 or 3.12 from the repository root. The CLI runs on CPU. The notebooks use the same Python modules. In Colab each notebook clones the repository if the modules are missing.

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

All simulation and explanation commands run offline after installation. Use `--seeds 1234` on the anomaly command for one run. In the anomaly notebook, `RETRAIN = True` runs all three experiments and `RETRAIN = False` loads the published results. The XAI section loads the recorded explanations by default. Change `RETRAIN_XAI` to `True` to regenerate the complete audit. The overview figure reads the anomaly and FD001 results from the same directory.

The export writes `simulated_signals.csv` with 50,000 rows, including warm-up observations. The compressed copy in `results/` contains the same rows. Join it to `anomaly_predictions.csv` on both `seed` and `index`. The scenario series have a separate noise stream and can be regenerated with `bench.simulation.scenarios(seed)`.

The FD001 downloader uses a [pinned mirror](https://github.com/jiaxiang-cheng/PyTorch-LSTM-for-RUL-Prediction/tree/7fe94452c27843f6a7bd1f794dcfb12bfd9d92de/CMAPSSData) and checks each SHA-256 digest. It refuses to overwrite different local files. Alternatively, obtain the [NASA C-MAPSS data](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) and put `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` in `data/`, then skip the downloader. The original filenames `train_01.txt`, `test_01.txt` and `truth_01.txt` are also accepted. Use only one complete release. The assignment of truth rows to engines follows ascending engine ID.

## Protocol

### Simulated multivariate time series

[The generator](bench/signals.py) produces 10,000 rows per seed. Each row has five simultaneous indices in arbitrary units. The channels have distinct seasonal shapes with a common period of 100 samples, two shared Gaussian AR(1) drivers and independent measurement noise. A fluctuation in the flow driver reaches demand first, orders one step later and shipments two steps later. Inventory and delay also depend on a second driver. The indices illustrate statistical dependence and do not enforce a physical stock balance.

The reference event spans zero-based indices 8000–8499. It adds a 20-step oscillation to demand, orders and shipments with amplitudes 2, 1.7 and 1.4 in generator scale units and phase offsets 0, 0.45 and 0.90 radians. The stress tests also halve those amplitudes, shift inventory and delay together, or change delay alone. In the dependence test the coefficient of the shared flow driver in shipments changes sign. This preserves the marginal distribution of shipments in law within the event while changing their lagged correlation with orders.

### Model fitting and leakage checks

Split the raw rows chronologically before forming windows. Each window is a **10 × 5** matrix. Only the five measurements enter the model. The seed, time index, split assignment and binary event label stay outside the LSTM and SVM.

| Raw indices, inclusive | Role | Windows |
| --- | --- | ---: |
| 0–4999 | Fit channel scaling, autoencoder, residual covariance and SVM | 4,991 |
| 5000–5999 | Select the epoch with minimum reconstruction MSE | 991 |
| 6000–6999 | Calibrate each detector on normal scores | 991 |
| 7000–9999 | Evaluate the frozen detectors | 2,991 |

A 24-unit LSTM encodes all five channels into a shared four-dimensional code. A second 24-unit LSTM decodes the repeated code to reconstruct each time step. Training runs for up to 30 epochs with patience five. After restoring the best validation checkpoint, flatten the 50 reconstruction residuals per window and whiten them with a Ledoit–Wolf covariance estimate fitted on training windows. The anomaly score is the negative decision function of an RBF one-class SVM (`nu=0.0055`, `gamma="scale"`). The baseline averages squared residuals across times and channels before whitening.

Each rule averages up to five consecutive scores through the current endpoint. An alarm occurs strictly above the corresponding empirical 99.5th percentile of calibration scores using the higher order statistic. This calibration does not guarantee a fixed false positive rate under temporal dependence or drift.

Each block starts with nine context rows. Windows and smoothing never cross block boundaries. A decision at time *t* uses data through *t* and is evaluated against the label at *t*. Every alarm counts individually, including alarms that persist after an event. There is no point adjustment or retrospective labelling. The tests check the effect of modifying future observations and reconstruct the reported metrics from saved decisions.

### Seasonal comparison

The summed spectra of the five standardised training channels identify a period of 100 samples in each of the five fresh runs. The training data also supply the mean for each channel and phase and a regularised covariance of the standardised phase residuals. The seasonal score is the trailing ten-sample mean of their squared Mahalanobis distances.

The seasonal rule alarms above its calibration maximum. The hybrid alarms when either the SVM or the seasonal score exceeds its respective calibration maximum. The standalone SVM retains its 99.5th percentile threshold. A repeating background and stable phase alignment are important for the seasonal rule. Changes in clock, period or phase can cause false alarms.

### Remaining useful life

FD001 has 20,631 run-to-failure training rows and 13,096 censored test rows. Each split has 100 distinct engines. The numeric IDs restart in the test file. The two files are never joined on engine ID.

1. Partition the training engines into five folds using seed 1234. Each model trains on 80 engines and selects its checkpoint on 20 separate engines. Fit the scaler from raw rows of the 80 engines only.
2. Build trailing 30-cycle windows within each engine. Sample training endpoints every three cycles from cycle 30. Use all eligible validation endpoints. The training and validation label for an endpoint at cycle *t* is the smaller of 125 and the cycles from *t* until failure. Failure time is used only for supervision.
3. Fit a 32-unit LSTM with a linear output, dropout 0.1, AdamW and gradient clipping. Restore the minimum validation RMSE checkpoint, with patience eight and a limit of 45 epochs.
4. Select the feature set with the lowest mean of the five restored validation RMSEs. This choice is made before opening the test data. Report all candidates for comparison.
5. Predict at the last available cycle for each test engine. Average the five nonnegative fold predictions with equal weights. Read the separate truth vector after prediction and report errors in cycles against **uncapped** truth. No test engine is discarded. Histories shorter than 30 cycles would use left padding with their first observed row. The shortest FD001 test history has 31 cycles.

The plain LSTM uses 14 sensor channels, two operating settings and the cycle index. The context LSTM uses the 14 sensor channels and cycle index with additional summaries of three sensor groups. The group averages combine related signals, reversing the sign of decreasing channels in the first group. A ten-cycle trailing mean and its change from the first twenty available cycles describe current condition and change from the initial state. Early summaries use only the prefix observed so far. The trend LSTM uses the recent group means, their changes from a prefix of up to 30 cycles, the difference between trailing ten-cycle and forty-cycle means, and the cycle index. It omits the individual sensor channels. The comparison therefore evaluates complete feature sets.

### Relationship to the paper

Tables 2 and 3 of the paper report FD001 RMSE 9.71, simulated accuracy 0.9836 and F-score 0.9698. The updated benchmarks use these figures as historical references. The architectures, splits, calibration, endpoint alignment and scoring conventions differ. The original anomaly notebook uses the normal class for precision and recall and macro averaging for F1. The revised notebook reports anomaly-positive metrics and macro-F1 separately. It scores 2,991 endpoints per five-channel run, compared with 2,989 in the paper’s single-channel experiment.

The original anomaly workflow standardised the test block separately, reused validation data during fitting and consulted test accuracy in the search. The revised workflow separates all four raw blocks before windowing. In the archived forecasting notebook the 120-cycle rule retained 63 engines. Its sample-based validation split shared 119 raw cycles of engine 96 across the boundary. Its training label referred to the cycle after the window. The current pipeline isolates engines and aligns both training and prediction to the last observed cycle. These observations refer to the archived code. They do not establish which exact run produced the published tables.

## Citation

H. D. Nguyen, K. P. Tran, S. Thomassey and M. Hamad (2021). [Forecasting and anomaly detection approaches using LSTM and LSTM Autoencoder techniques with the applications in supply chain management](https://doi.org/10.1016/j.ijinfomgt.2020.102282). *International Journal of Information Management*, 57, 102282.

A. Saxena and K. Goebel (2008). *Turbofan Engine Degradation Simulation Data Set*. NASA Ames Prognostics Data Repository, Moffett Field, CA.
