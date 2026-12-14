# Explainable AI by design for multivariate anomaly detection

[Run the notebook](https://colab.research.google.com/github/kimphuctran/Forecasting_Anomaly_Detection_Auto_LSTM/blob/master/Anomaly_detection/LSTM_Autoencorder.ipynb) · [Results and diagnostics](results/xai.json) · [Example matrices](results/xai_examples.json) · [Benchmark](README.md)

An alarm answers two different questions. **Why did the score exceed its limit?** The signed components below reproduce that score. **Which measured variable changed?** The simulation tests this second question separately because a correct sum can still rank the wrong variable first.

The LSTM detectors attribute the score to reconstruction residuals. The seasonal detector attributes the score to deviations from a phase profile. The additional additive detector uses explicit terms for individual measurements and lagged relationships. The LSTM representation remains nonlinear and each reconstruction can depend on the entire input window. None of these decompositions establishes a physical root cause.

## Read an alarm

![Two simulated alarms with their signed heat maps and channel totals](results/xai.png)

These are the first alarms inside two different injected events for seed 3400. Event labels select these examples after scoring. Each heat map has its own colour scale.

- At index 7460 in the delay intervention, the LSTM–SVM baseline is −3.9351 and the contributions sum to 4.1962. The score of 0.2610 exceeds 0.0670. The delay residuals account for the largest channel total, +1.9105.
- At index 7462 in the dependence intervention, the additive detector scores 1.4810 against 1.4281. The largest term is +0.2384 for orders one step before shipments. The largest channel total is +0.4303 for shipments. These are two views of the same evidence. Adding them together would count part of the score twice.

## From measurements to a decision

At endpoint $t$, the detector raises an alarm if its score $S_t$ is strictly greater than a fixed calibration limit $L$. Each explanation contains a baseline $b$ and a matrix of contributions $C$ in score units. Its rows run from oldest to newest, its columns follow the five measurements, and $t$ is the last row. The amount above or below the threshold is

$$
S_t-L=(b-L)+\sum_{\tau\le t}\sum_j C_{\tau j}.
$$

Summing the matrix down the rows ranks channels by signed contribution. Summing across each row ranks timestamps. A negative value reduces the score. If a method has a shorter available history at the beginning of a block, earlier cells have zero weight. No history crosses a split boundary.

### Additive detector for individual variables and lagged relationships

[The detector](bench/relations.py) learns the seasonal period, phase means and channel scales from normal training rows. Write $z_{t,j}$ for the standardised observation after subtracting its channel's phase mean. For each of the ten distinct channel pairs, the detector selects the lag in $[-3,3]$ with the largest absolute training correlation. A positive lag in the exported pair name means the first channel precedes the second. A negative lag reverses their roles. All alignments use valid row pairs without wrapping.

For each pair $p$, let $u$ be its earlier channel and $v$ its later channel, $k$ the absolute lag and $s$ the sign of the selected correlation. The contrast is $d_{t,p}=z_{t,v}-s z_{t-k,u}$. Its mean and standard deviation are estimated on training pairs. The standard deviation has a numerical floor of $10^{-6}$. The detector computes

$$
S_t=\frac{1}{10}\sum_{j=1}^5 \operatorname{avg}_{40}(z_{t,j}^2)
+\frac{1}{20}\sum_{p=1}^{10}\operatorname{avg}_{40}
\left[\left(\frac{d_{t,p}-\mu_p}{\sigma_p}\right)^2\right].
$$

Each average uses up to 40 valid terms ending at $t$. Single channels and pair contrasts each receive half of the total weight. The model calibrates its 99.5th percentile on separate normal rows. The score itself is the sum of the 15 reported terms. To display the same score by time and channel, each pair term is shared equally by its two contributing observations. This symmetric allocation is a convention. With the extra three lag positions the matrix spans up to 43 observations. The longer average can delay an alarm and keep it active after an event ends.

### LSTM and one-class SVM

[The scoring code](bench/anomaly.py) works in the coordinates of the original 10 × 5 residual matrix. Let $x$ be a flattened row of residuals after subtracting the training residual centre. Let $W$ be the fitted whitening transform, $s_i$ a whitened support vector, $\alpha_i$ its weight and $\rho$ the SVM offset. With $d_i=\lVert xW-s_i\rVert^2$ and $d_i^0=\lVert s_i\rVert^2$, the negative decision function and its baseline are

$$
S(x)=\rho-\sum_i\alpha_i e^{-\gamma d_i},
\qquad b=S(0).
$$

Each squared distance change separates into residual coordinates. The kernel converts this change to a score difference through a secant factor.

$$
q_{ij}=x_j\big[(xW-2s_i)W^\top\big]_j,
\qquad \sum_j q_{ij}=d_i-d_i^0.
$$

$$
C_j=\sum_i\alpha_i q_{ij}
\frac{e^{-\gamma d_i^0}-e^{-\gamma d_i}}{d_i-d_i^0}.
$$

At equal distances the ratio is $\gamma e^{-\gamma d_i^0}$. The implementation uses `expm1` for nearby distances. Thus $b+\sum_j C_j=S(x)$. This allocation depends on the specified baseline and the symmetric division of cross terms. A large contribution identifies a reconstruction discrepancy, which may reflect several inputs.

For reconstruction MSE, each term is its squared residual divided by 50 and the baseline is zero. For both LSTM rules, the contributions from the last five windows are aligned by timestamp before averaging. Overlapping ten-step windows therefore cover at most 14 timestamps. The baseline enters only once.

### Seasonal and hybrid decisions

[The seasonal rule](bench/periodic.py) uses a regularised training precision matrix $P$. It assigns $z_{t,j}(z_tP)_j/10$ to each channel at each of the ten timestamps. These contributions sum to the mean squared Mahalanobis distance. A channel can have negative contributions due to covariance.

The hybrid rule takes the logical OR of two tests against the separate SVM and seasonal calibration maxima. Its explanation reports both margins in their respective units. A standalone SVM alarm can fall below the stricter hybrid SVM limit.

## Reproduce the audit

```bash
python -m bench.xai --output runs
python -m bench.xai_plot --results runs
python -m pytest -q
```

The first command fits the models once per seed. The second draws the example figure. The tests verify the published files and separately exercise scoring, time alignment, training-only estimates, calibration and prefix invariance. To inspect any eligible time, including a missed event, run the following from the repository root.

```python
import numpy as np
from bench import xai
from bench.signals import CHANNELS
from bench.simulation import scenarios

seed = 3400
model, rule = xai.fit_models(seed)
block = next(x for name, x, _ in scenarios(seed) if name == "dependence_drop")
record = xai.inspect_endpoint(model, rule, block, index=7462)
item = record["relations"]
totals = np.asarray(item["cells"]).sum(axis=0)
print(dict(zip(CHANNELS, totals)))
print(item["score"], item["threshold"], item["margin"], item["alarm"])
print(max(item["terms"].items(), key=lambda p: p[1]))
print(record["hybrid"])
```

The bundled scenarios use indices 7000–9999 with first scored endpoint 7009. For another block, provide its actual starting index in `offset` so the phase is aligned. The interactive notebook can read the stored examples without fitting.

## Recorded outputs

| Data | Seeds | Scored endpoints | Alarm rows |
| --- | --- | ---: | --- |
| Reference oscillation | 1234–1238 | 14,955 | [CSV.gz](results/xai_reference.csv.gz) |
| Paired stress tests | 1234–1238 | 89,730 | [CSV.gz](results/xai_stress.csv.gz) |
| Earlier comparison | 2400–2404 | 89,730 | [CSV.gz](results/xai_comparison.csv.gz) |
| Additional holdout | 3400–3404 | 89,730 | [CSV.gz](results/xai_holdout.csv.gz) |

Each file contains every positive decision of the four component detectors, including false positives. A row is keyed by `seed`, `scenario`, `index` and `method`. The five channel columns are signed score contributions. `peak_index` and `peak_value` identify the largest **row sum** in the matrix. `top_term` and `term_value` describe the largest of the 15 direct terms for the relation detector. For a hybrid decision, take the union of rows with `hybrid_trigger` equal to one, grouping by seed, scenario and index.

The [audit report](results/xai.json) includes calibration limits, learned pair parameters, per-run counts, means and the maximum score discrepancy across **all** endpoints. The [example matrices](results/xai_examples.json) cover first in-event alarms and the first false alarm on the normal control when present. The 284,145 scored endpoints include matched comparisons, shared backgrounds and overlapping windows. They are dependent observations.

For localisation, the target set contains the first three channels during each oscillation, inventory and delay during their joint shift, delay alone during the single-channel shift, and shipments during the dependence change. Only the shipment loading changes in that last intervention, although several pairwise relationships can respond. The target set is used only after scoring. A random uniform ranking would hit these sets with probabilities 60%, 40%, 20% and 20% respectively. The largest signed contribution wins, with ties resolved in channel order.

`top1_rate` divides the number of correctly localised true alarms by all true alarms. It is undefined when there are no true alarms. `joint_rate` divides that count by all 500 anomalous timestamps in the series. The latter includes misses. Rates are averaged across the five seeds. The hybrid has two potentially active explanations and no combined channel ranking.
