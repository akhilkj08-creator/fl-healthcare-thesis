# Federated learning prototype for privacy-preserving healthcare analysis

A simulator of a multi-hospital network that trains a readmission-risk model without sharing patient
records. It compares a centralised model, local-only models, **FedAvg** and **FedProx**, with and
without **record-level differential privacy**, and measures accuracy against the privacy budget (ε),
the number of communication rounds and the bytes transmitted.

Data: public UCI "Diabetes 130-US Hospitals for Years 1999-2008" (30-day readmission, 69,990 patients
after preprocessing). The hospitals are simulated: 5 sites, three heterogeneity scenarios.

## What it does

- Simulates 5 hospitals with unequal sizes and label skew (scenarios S0 IID, S1 moderate, S2 strong).
- Trains a logistic-regression model with FedAvg or FedProx (synchronous rounds).
- Adds differential privacy: per-record clipping, Gaussian noise, Poisson sampling, and a Renyi
  accountant that calibrates the noise to a target ε (δ = 1e-5).
- Reports ROC-AUC as a share of the centralised model, the bytes sent, and bootstrap confidence intervals.
- Runs a grid of 3 scenarios x 2 algorithms x 6 privacy budgets x 5 round counts x 20 seeds (3,600 runs).

## Headline results (FedProx, scenario S1, 20 rounds; share of centralised ROC-AUC)

| Privacy budget | No noise | ε = 4 | ε = 1 | ε = 0.5 |
|:--|:--|:--|:--|:--|
| Ratio | 0.971 | 0.948 | 0.923 | 0.898 |

- Without privacy noise, federation keeps 95% of the centralised ROC-AUC after 5 rounds (S0, S1) and
  after 50 rounds under strong label skew (S2).
- With differential privacy, the 95% target holds with confidence from ε = 4 (50 rounds, 0.53 MB of traffic)
  for similar or moderately different hospitals; it is not met at any tested budget under strong skew.
- Extra rounds help only for ε of 4 or more; at ε of 2 or less the best result comes near 20 rounds.
- Traffic is 10.6 KB per round for 5 sites (265 parameters).

Details are in `results/summary.md`. Example figure: `results/preview_S1.png`.

## Files

- `fl_experiment.py`: the simulator (`run` and `analyse` commands).
- `results/`: run logs (`runs.csv`, `runs_k10.csv`, `baselines.csv`), tables (`table_4_*.csv`), figures and `summary.md`.
- `requirements.txt`: Python packages.

## Run it

```bash
pip install -r requirements.txt

# quick demo, no dataset needed (a few minutes)
python fl_experiment.py run --synthetic --quick --seeds 2 --out demo
python fl_experiment.py analyse --out demo

# full experiment: download diabetic_data.csv from the UCI repository first
python fl_experiment.py run --data diabetic_data.csv --out results    # about 1.5 h on 2 cores
python fl_experiment.py analyse --out results
```

## Notes

- The dataset is not included. Get it from the UCI Machine Learning Repository ("Diabetes 130-US
  Hospitals for Years 1999-2008"). [Add citation and licence.]
- The results are simulation results on one public dataset with a linear model; they do not replace a
  deployment study. Partition seeds in the reported runs were not fixed, so a rerun gives statistically
  equivalent, not identical, numbers.
