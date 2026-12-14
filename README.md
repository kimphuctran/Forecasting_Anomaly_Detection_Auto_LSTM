# LSTM forecasting and anomaly detection

This repository accompanies [Nguyen, Tran, Thomassey and Hamad (2021)](https://doi.org/10.1016/j.ijinfomgt.2020.102282). The current implementation revisits the two public examples with chronological anomaly detection and engine-level validation. The [original notebooks and figures](https://github.com/kimphuctran/Forecasting_Anomaly_Detection_Auto_LSTM/tree/a5b75c0912637557d391840366aa93865f3d17c0) remain available for historical comparison. The private retail data are outside this benchmark.

| Experiment | Notebook | Colab |
| --- | --- | --- |
| Simulated anomalies | [LSTM autoencoder and one-class SVM](Anomaly_detection/LSTM_Autoencorder.ipynb) | [Run in Colab](https://colab.research.google.com/github/kimphuctran/Forecasting_Anomaly_Detection_Auto_LSTM/blob/master/Anomaly_detection/LSTM_Autoencorder.ipynb) |
| NASA C-MAPSS FD001 | [Remaining useful life](Time_Series_Prediction/Lstm.ipynb) | [Run in Colab](https://colab.research.google.com/github/kimphuctran/Forecasting_Anomaly_Detection_Auto_LSTM/blob/master/Time_Series_Prediction/Lstm.ipynb) |

## Benchmark results

### Simulated signal

Each of the five seeds (1234–1238) contributes 2,991 scored endpoints. Entries show the mean across runs, with the sample standard deviation for macro-F1. Precision, recall and binary F1 use anomaly as the positive class.

| Score from LSTM residuals | Precision | Recall | Anomaly F1 | Macro-F1 | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| One-class SVM | 0.9446 | 0.9916 | 0.9674 | 0.9803 ± 0.0079 | 0.9888 |
| Reconstruction MSE | 0.9458 | 0.9920 | 0.9683 | 0.9808 ± 0.0066 | 0.9891 |

For seed 1234 the one-class SVM detects 496 of 500 anomalous observations, with 54 false positives and macro-F1 0.9665. Reconstruction MSE gives macro-F1 0.9698 on this seed. The two mean scores are close. Five noise realisations of one event type do not establish that one detector is generally better.

[Raw labelled simulations, CSV.gz](results/simulated_signals.csv.gz) · [Endpoint scores and alarms](results/anomaly_predictions.csv) · [Thresholds, metrics and learning curves](results/anomaly.json)

### Sensitivity to the simulated event

For each seed the same calibrated SVM is applied to four new, paired signals. In the control without an event, 0.61% of endpoints trigger false alarms on average.

| Injected event | Precision | Recall | Anomaly F1 |
| --- | ---: | ---: | ---: |
| Oscillation, amplitude 2 | 0.9494 | 0.9880 | 0.9681 |
| Oscillation, amplitude 1 | 0.9432 | 0.6480 | 0.7642 |
| Sustained level shift of +2 | 0.8617 | 0.3248 | 0.4709 |

[Stress test results by scenario and seed](results/simulation.json)

### Additional comparison on fresh seeds

The three detectors below use new seeds 2400–2404. The three event columns report the mean pointwise anomaly F1 across those seeds. The final column reports the mean false positive rate on paired normal controls.

| Rule | Oscillation, amplitude 2 | Oscillation, amplitude 1 | Level shift of +2 | Normal control false alarms |
| --- | ---: | ---: | ---: | ---: |
| Original SVM rule | 0.9736 | 0.7243 | 0.4747 | 0.515% |
| Seasonal residual alone | 0.9735 | 0.9739 | 0.9748 | 0.702% |
| SVM and seasonal residual (either exceeds its limit) | 0.9700 | 0.9711 | 0.9695 | 0.789% |

The seasonal check alone gave the highest F1 on weak oscillations and level shifts. The original SVM rule raised the fewest false alarms on normal controls. The estimator identified a period of 100 samples from the normal training block in each run. These simulations have a strictly repeating background and a stable sampling clock. The results are specific to those conditions.

[Per-seed metrics](results/periodic.json) · [Decisions and scores for all 59,820 endpoints, CSV.gz](results/periodic_predictions.csv.gz)

### FD001 remaining useful life

The **trend** model was selected by mean validation RMSE before test scoring. The test columns give errors in cycles at each engine's final observation. The rightmost columns separate the two history-length groups for comparison with the archive.

| LSTM features | Validation RMSE, capped | Test RMSE, all 100 | Test MAE, all 100 | RMSE, 63 with ≥120 cycles | RMSE, 37 with <120 cycles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain | 15.170 | 17.287 | 12.776 | 16.940 | 17.861 |
| Context | 7.538 | 11.625 | 8.185 | 7.334 | 16.543 |
| Trend | 7.255 | 11.314 | 7.819 | 7.149 | 16.091 |

The trend LSTM reduced all-engine RMSE by 34.55% relative to the plain LSTM in this run. Its RMSE was 7.149 cycles for the 63 longer histories and 16.091 for the other 37. The all-engine result of 11.314 cycles remains above the historical 9.71. The comparison with the paper is descriptive because the protocols differ.

[Predictions for all engines](results/rul_predictions.csv) · [Data hashes, validation folds, epochs and metrics](results/rul.json)

![Simulated signal and detector score with the injected event shaded, followed by observed versus predicted remaining life on FD001](results/benchmark.png)

The recorded runs used Python 3.12.16 on CPU, PyTorch 2.15.0+cpu, NumPy 2.3.5 and scikit-learn 1.8.0. Training can vary slightly across builds and processors. The tests recompute the headline scores from the prediction files in this repository.

## Run locally

Use Python 3.11 or 3.12 from the repository root. The CLI runs on CPU. The notebooks use the same Python modules. In Colab each notebook clones the repository if the modules are missing.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m bench.anomaly --output runs
python -m bench.simulation --output runs --export
python -m bench.periodic --output runs
python -m bench.fd001 --data data
python -m bench.rul --data data --output runs
```

The three simulation commands require no downloads after installation. The export includes all 50,000 original observations across five seeds with the split, timestamp, value and label. To run just the historical noise seed, add `--seeds 1234` to the anomaly command. Use a separate output directory for each experiment to preserve earlier results.

The FD001 downloader uses a [pinned mirror](https://github.com/jiaxiang-cheng/PyTorch-LSTM-for-RUL-Prediction/tree/7fe94452c27843f6a7bd1f794dcfb12bfd9d92de/CMAPSSData) and checks each SHA-256 digest. It refuses to overwrite different local files. Alternatively, obtain the [NASA C-MAPSS data](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) and put `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` in `data/`, then skip the downloader. The original filenames `train_01.txt`, `test_01.txt` and `truth_01.txt` are also accepted. Use only one complete release. The assignment of truth rows to engines follows ascending engine ID.

## Protocol

### Simulated signal

The original time series is a sum of two sinusoids and Gaussian noise with standard deviation 0.2. The injected component is a negative sinusoid of amplitude 2 and frequency 5 Hz. The sample interval is 0.01 seconds. Exactly 500 observations have label 1, starting at raw zero-based index 8000 and ending at 8499. The original random stream is reproduced by NumPy RandomState with seed 1234.

| Raw indices, inclusive | Role | Windows of length 10 |
| --- | --- | ---: |
| 0–4999 | Fit standardisation, autoencoder and SVM | 4,991 |
| 5000–5999 | Restore the epoch with minimum reconstruction MSE | 991 |
| 6000–6999 | Calibrate each detector from normal scores | 991 |
| 7000–9999 | Evaluate once the model and thresholds are fixed | 2,991 |

The LSTM encoder maps a ten-point window to a two-dimensional code. The decoder reconstructs the whole window. The RBF one-class SVM receives ten reconstruction residuals per window. The comparison detector uses mean squared reconstruction error. Both scores use a trailing mean of up to five values and a fixed 99.5th percentile of the corresponding calibration scores. This empirical choice does not guarantee a particular false-alarm rate under dependence or drift.

Each decision at time *t* uses measurements through *t*, including the current observation. The first nine points of each block provide context. Scores never look ahead. Every alarm contributes individually to the confusion matrix, including alarms that persist after an event. No point adjustment is applied.

The simulation stress test reuses the fitted detector within each seed. It generates an independent noise stream with a random event onset, holds that noise and onset fixed across the positive cases, and includes a matched control with no event. A false positive rate on the control is the fraction of scored timestamps with an alarm.

### Optional periodic check

The stress tests exposed reduced sensitivity to weaker oscillations and sustained changes in level. That observation motivated a separate experiment on fresh seeds 2400–2404. Its signal types follow the same simulation family, so the results describe sensitivity to new noise and onsets within this family.

The dominant Fourier peak of normal training observations defines an integer period. The normal profile is the mean by phase. At each endpoint, the seasonal score is the average squared deviation from that profile over the ten most recent samples. The hybrid raises an alarm when the SVM score or the seasonal score exceeds its respective maximum on the normal calibration block. The comparison includes the original SVM rule at its 99.5th percentile and the seasonal rule alone at its calibration maximum. Both representation and threshold differ between the original and the hybrid detectors.

This extension assumes a stable sampling clock, a repeating pattern and known phase alignment. Changes in period, phase or sampling can cause false alarms. Its performance should be checked on the intended process before deployment.

### Remaining useful life

FD001 has 20,631 run-to-failure training rows and 13,096 censored test rows. Each split has 100 distinct engines. The numeric IDs restart in the test file. The two files are never joined on engine ID.

1. Partition the training engines into five folds using seed 1234. Each model trains on 80 engines and selects its checkpoint on 20 separate engines. Fit the scaler from raw rows of the 80 engines only.
2. Build trailing 30-cycle windows within each engine. Sample training endpoints every three cycles from cycle 30. Use all eligible validation endpoints. The training and validation label for an endpoint at cycle *t* is the smaller of 125 and the cycles from *t* until failure. Failure time is used only for supervision.
3. Fit a 32-unit LSTM with a linear output, dropout 0.1, AdamW and gradient clipping. Restore the minimum validation RMSE checkpoint, with patience eight and a limit of 45 epochs.
4. Select the feature set with the lowest mean of the five restored validation RMSEs. This choice is made before opening the test data. Report all candidates for comparison.
5. Predict at the last available cycle for each test engine. Average the five nonnegative fold predictions with equal weights. Read the separate truth vector after prediction and report errors in cycles against **uncapped** truth. No test engine is discarded. Histories shorter than 30 cycles would use left padding with their first observed row. The shortest FD001 test history has 31 cycles.

The plain LSTM uses 14 sensor channels, two operating settings and the cycle index. The context LSTM uses the 14 sensor channels and cycle index with additional summaries of three sensor groups. The group averages combine related signals, reversing the sign of decreasing channels in the first group. A ten-cycle trailing mean and its change from the first twenty available cycles describe current condition and change from the initial state. Early summaries use only the prefix observed so far. The trend LSTM uses the recent group means, their changes from a prefix of up to 30 cycles, the difference between trailing ten-cycle and forty-cycle means, and the cycle index. It omits the individual sensor channels. The comparison therefore evaluates complete feature sets.

### Relationship to the paper

Tables 2 and 3 of the paper report FD001 RMSE 9.71, simulated accuracy 0.9836 and F-score 0.9698. The updated benchmarks use these figures as historical references. The architectures, splits, calibration, endpoint alignment and scoring conventions differ. The original anomaly notebook uses the normal class for precision and recall and macro averaging for F1. The revised notebook reports anomaly-positive metrics and macro-F1 separately. It scores 2,991 endpoints, compared with 2,989 in the paper.

The original anomaly workflow standardised the test block separately, reused validation data during fitting and consulted test accuracy in the search. The revised workflow separates all four raw blocks before windowing. In the archived forecasting notebook the 120-cycle rule retained 63 engines. Its sample-based validation split shared 119 raw cycles of engine 96 across the boundary. Its training label referred to the cycle after the window. The current pipeline isolates engines and aligns both training and prediction to the last observed cycle. These observations refer to the archived code. They do not establish which exact run produced the published tables.

## Citation

H. D. Nguyen, K. P. Tran, S. Thomassey and M. Hamad (2021). [Forecasting and anomaly detection approaches using LSTM and LSTM Autoencoder techniques with the applications in supply chain management](https://doi.org/10.1016/j.ijinfomgt.2020.102282). *International Journal of Information Management*, 57, 102282.

A. Saxena and K. Goebel (2008). *Turbofan Engine Degradation Simulation Data Set*. NASA Ames Prognostics Data Repository, Moffett Field, CA.
