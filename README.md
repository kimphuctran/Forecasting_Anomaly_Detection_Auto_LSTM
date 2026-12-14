# LSTM forecasting and anomaly detection

This repository accompanies [Nguyen, Tran, Thomassey and Hamad (2021)](https://doi.org/10.1016/j.ijinfomgt.2020.102282). The current implementation revisits the two public examples with chronological anomaly detection and engine-level validation. The [original notebooks and figures](https://github.com/kimphuctran/Forecasting_Anomaly_Detection_Auto_LSTM/tree/a5b75c0912637557d391840366aa93865f3d17c0) remain available for historical comparison. The private retail data are outside this benchmark.

| Experiment | Notebook | Colab |
| --- | --- | --- |
| Simulated anomalies | [LSTM autoencoder and one-class SVM](Anomaly_detection/LSTM_Autoencorder.ipynb) | [Run in Colab](https://colab.research.google.com/github/kimphuctran/Forecasting_Anomaly_Detection_Auto_LSTM/blob/master/Anomaly_detection/LSTM_Autoencorder.ipynb) |
| NASA C-MAPSS FD001 | [Remaining useful life](Time_Series_Prediction/Lstm.ipynb) | [Run in Colab](https://colab.research.google.com/github/kimphuctran/Forecasting_Anomaly_Detection_Auto_LSTM/blob/master/Time_Series_Prediction/Lstm.ipynb) |

## Run locally

Use Python 3.11 or 3.12 from the repository root. The CLI runs on CPU. The notebooks use the same Python modules. In Colab each notebook clones the repository if the modules are missing.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m bench.anomaly --output runs
python -m bench.simulation --output runs --export
python -m bench.fd001 --data data
python -m bench.rul --data data --output runs
```

The two simulation commands require no downloads after installation. The export includes all 50,000 original observations across five seeds with the split, timestamp, value and label. To run just the historical noise seed, add `--seeds 1234` to the anomaly command. Use a separate output directory for each experiment to preserve earlier results.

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

### Remaining useful life

FD001 has 20,631 run-to-failure training rows and 13,096 censored test rows. Each split has 100 distinct engines. The numeric IDs restart in the test file. The two files are never joined on engine ID.

1. Partition the training engines into five folds using seed 1234. Each model trains on 80 engines and selects its checkpoint on 20 separate engines. Fit the scaler from raw rows of the 80 engines only.
2. Build trailing 30-cycle windows within each engine. Sample training endpoints every three cycles from cycle 30. Use all eligible validation endpoints. The training and validation label for an endpoint at cycle *t* is the smaller of 125 and the cycles from *t* until failure. Failure time is used only for supervision.
3. Fit a 32-unit LSTM with a linear output, dropout 0.1, AdamW and gradient clipping. Restore the minimum validation RMSE checkpoint, with patience eight and a limit of 45 epochs.
4. Predict at the last available cycle for each test engine. Average the five nonnegative fold predictions with equal weights. Read the separate truth vector after prediction and report errors in cycles against **uncapped** truth. No test engine is discarded. Histories shorter than 30 cycles would use left padding with their first observed row. The shortest FD001 test history has 31 cycles.

The plain LSTM uses 14 sensor channels, two operating settings and the cycle index. The context LSTM uses the 14 sensor channels and cycle index with additional summaries of three sensor groups. The group averages combine related signals, reversing the sign of decreasing channels in the first group. A ten-cycle trailing mean and its change from the first twenty available cycles describe current condition and change from the initial state. Early summaries use only the prefix observed so far. The two models compare complete feature sets.

### Relationship to the paper

Tables 2 and 3 of the paper report FD001 RMSE 9.71, simulated accuracy 0.9836 and F-score 0.9698. These are historical references. The architectures, splits, calibration, endpoint alignment and scoring conventions differ. The original anomaly notebook uses the normal class for precision and recall and macro averaging for F1. The revised notebook reports anomaly-positive metrics and macro-F1 separately. It scores 2,991 endpoints, compared with 2,989 in the paper.

The original anomaly workflow standardised the test block separately, reused validation data during fitting and consulted test accuracy in the search. The revised workflow separates all four raw blocks before windowing. In the archived forecasting notebook the 120-cycle rule retained 63 engines. Its sample-based validation split shared 119 raw cycles of engine 96 across the boundary. Its training label referred to the cycle after the window. The current pipeline isolates engines and aligns both training and prediction to the last observed cycle. These observations refer to the archived code. They do not establish which exact run produced the published tables.

## Citation

H. D. Nguyen, K. P. Tran, S. Thomassey and M. Hamad (2021). [Forecasting and anomaly detection approaches using LSTM and LSTM Autoencoder techniques with the applications in supply chain management](https://doi.org/10.1016/j.ijinfomgt.2020.102282). *International Journal of Information Management*, 57, 102282.

A. Saxena and K. Goebel (2008). *Turbofan Engine Degradation Simulation Data Set*. NASA Ames Prognostics Data Repository, Moffett Field, CA.
