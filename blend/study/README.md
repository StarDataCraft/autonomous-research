# When does a learned blend beat a simple average?

**Keep the equal average as a baseline.** Under grouped validation on red wine the learned blend beat the stronger individual regressor by 1.37%, yet its advantage over the average was only 0.000046 RMSE. On white wine the learned blend did outperform the average, but improved only 0.26% on the better single model.

[Study design](DESIGN.md) · [All 18 initial runs](scores.csv) · [White wine follow-up and red replication](wine-results.txt) · [Try five-column input](yacht.csv)

## Predicting unseen groups

The target units differ. Compare models within each row. The table gives mean pooled outer RMSE across three split seeds, lower is better. Gain compares the nested blend with the better of Ridge and Extra Trees by mean RMSE. Wins count seeds where the blend beat both.

| Dataset | Rows / groups | Ridge | Extra Trees | Equal | Learned | Gain | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Yacht | 308 / 22 | 8.91744 | **1.04464** | 4.55871 | 1.04771 | −0.29% | 1/3 |
| Airfoil | 1,503 / 106 | 4.86859 | **2.46185** | 3.26093 | 2.46921 | −0.30% | 1/3 |
| Red wine | 1,599 / 1,359 | 0.65345 | 0.63936 | 0.63064 | **0.63060** | +1.37% | 3/3 |
| White wine, follow-up | 4,898 / 3,961 | 0.75466 | 0.70206 | 0.70921 | **0.70025** | +0.26% | 3/3 |

Only red wine passed the preselected 1% and three-win screen. On Airfoil, the change in validation question mattered more than blending. For Extra Trees, mean RMSE rose from 1.517 on shuffled rows to 2.462 on unseen test settings, about 62%. This is relevant if a new request involves new settings. If the goal is to interpolate frequencies at known settings, the row split addresses a different use case.

## How much evidence favors learning the weight?

The follow-up fitted a fresh model on each table and repeated the red results to within 1e-10. Histogram gradient boosting scored 0.65084 on red and 0.70757 on white. A paired bootstrap resampled whole feature groups 4,000 times. The table gives the 2.5th and 97.5th percentiles of learned RMSE minus baseline RMSE. Negative favors learning.

| Table | vs Extra Trees | vs equal |
|---|---:|---:|
| Red | [−0.01463, −0.00284] | [−0.00153, +0.00144] |
| White | [−0.00427, +0.00077] | [−0.01340, −0.00462] |

A small change in which groups are represented could reverse the ordering against one of the two baselines on each table. These ranges hold predictions fixed. They omit retraining uncertainty. The wine tables share a data source, and no model trained on red is evaluated on white. A stronger follow-up would use a separately collected test set and freeze the model choice before scoring.

## Reproduce

In this directory, use Python with NumPy 2.3.5 and scikit-learn 1.8.0. The scripts fetch public UCI archives, verify SHA-256 and cache them locally. Both accept an optional cache directory. Compare numeric results with tolerance for floating-point reduction order.

```sh
python transfer.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python wine.py
```

[transfer.py](transfer.py) checks disjoint groups and exactly one held-out prediction per row for every grouped split. [wine.py](wine.py) checks the repeated red experiment. The shortcut column in scores.csv calculates a diagnostic from existing predictions, with potential indirect label reuse. All decisions above use nested weights fitted within the outer training set.

## Data credits

- J. Gerritsma, R. Onnink and A. Versluis, [Yacht Hydrodynamics](https://doi.org/10.24432/C5XG7R), UCI. The [example CSV](yacht.csv) retains the 308 resistance targets and adds group-fold IDs, out-of-fold predictions and inner-fitted weights from seed 7. Adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Thomas Brooks, D. Pope and Michael Marcolini, [Airfoil Self-Noise](https://doi.org/10.24432/C5VW2C), UCI.
- Paulo Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis, [Wine Quality](https://doi.org/10.24432/C56S3T), UCI.
