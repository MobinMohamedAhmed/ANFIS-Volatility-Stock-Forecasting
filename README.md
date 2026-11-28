# ANFIS-Volatility-Stock-Forecasting

Forecasting the next-5-day volatility of the S&P 500 (SPY, 2015-2025) with a first-order Takagi-Sugeno **ANFIS** (Adaptive Neuro-Fuzzy Inference System), written from scratch in NumPy, and comparing it with persistence, a training-mean forecast, a linear regression and an MLP.

Course project for ACIT4620 Computational Intelligence (OsloMet), Group 9, topic A2 (Fuzzy Systems).

**Research question:** can an 8-rule ANFIS forecast next-week volatility as accurately as an MLP while giving rules that can be read and interpreted?

## Main results (test set, 2024-2025)

| Model | Parameters | MAE % | RMSE % |
|---|---|---|---|
| Training mean | 1 | 0.349 | 0.616 |
| Persistence | 0 | 0.366 | 0.625 |
| HAR-style linear regression | 4 | 0.324 | 0.550 |
| MLP (8 neurons) | 41 | **0.313** | **0.549** |
| ANFIS (8 rules) | 44 | 0.319 | 0.553 |

The ANFIS is about 13% better than persistence (MAE) and as accurate as the MLP and the linear model (block-bootstrap intervals for the differences contain 0), not more accurate. Its value is the readable rule structure: a calm-market rule driven by 20-day volatility and a turbulent-market rule driven by 5-day volatility. Details are in the report and the notebook.

## Files

| File | What it is |
|---|---|
| `anfis_forecaster.ipynb` | Main notebook: data, features, split, baselines, MLP, ANFIS (class, gradient check, training), test comparison, interpretation |
| `01_data.ipynb` | Earlier Colab notebook for the data and baseline steps (not needed to reproduce the results) |
| `sp500_daily.csv` | Raw SPY daily prices (not tracked by git, see "Data" below) |
| `features.csv` | Inputs and target, created by the main notebook (not tracked by git) |
| `report/` | LaTeX source of the report (`main.tex`) and its `figures/` |

## Requirements

- **Language:** Python 3.11
- **Libraries** (versions used): NumPy 2.4.6, pandas 3.0.5, scikit-learn 1.9.0, Matplotlib 3.11.1, plus Jupyter (ipykernel 7.3.0 / JupyterLab 4.6.3) to run the notebook. Other recent versions should also work.
- **Platform:** developed and tested on macOS (Apple silicon) in VS Code. Any OS with Python 3.11 and Jupyter works. No GPU is needed.
- **Run time:** under 5 minutes on a laptop for the whole notebook.
- **Randomness:** all random choices are seeded (`np.random.seed(42)`, `random_state` for the MLP, `seed` for the ANFIS random starts), so a full run reproduces the reported numbers.

## How to run

```bash
git clone https://github.com/MobinMohamedAhmed/ANFIS-Volatility-Stock-Forecasting.git
cd ANFIS-Volatility-Stock-Forecasting

python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install numpy pandas scikit-learn matplotlib jupyterlab ipykernel

# put sp500_daily.csv in this folder (see "Data"), then:
jupyter lab anfis_forecaster.ipynb
```

In the notebook, choose **Kernel > Restart Kernel and Run All Cells**. The cells must run in order from the top: one early cell writes `features.csv`, and later cells read it.

## Data

`sp500_daily.csv` is not stored in git, so it has to be created once. It must end up in the project folder, next to `anfis_forecaster.ipynb`, with the columns `Date,Open,High,Low,Close,Volume`: SPY (an ETF that tracks the S&P 500) daily dividend-adjusted prices from 2015-01-02 to 2025-12-31 (2766 trading days).

**Steps to download it with [yfinance](https://pypi.org/project/yfinance/)** (a library that downloads Yahoo Finance data; it is only needed for this step):

1. **Install it.** `pip` is Python's package installer. Install into the same Python environment the notebook runs in, otherwise the notebook will not find it. Use one of the two options:
   - *In a notebook cell:* run `%pip install yfinance`. This installs into the notebook's own environment.
   - *In a terminal:* activate the project venv first (`source .venv/bin/activate`, on Windows `.venv\Scripts\activate`), then run `pip install yfinance`.
2. **Restart the kernel** (in Jupyter or VS Code: Restart), so the notebook can see the new package.
3. **Run this code** in a new cell. It saves `sp500_daily.csv` in the notebook's folder:

```python
import yfinance as yf

df = yf.download("SPY", start="2015-01-01", end="2026-01-01", auto_adjust=True, progress=False)
df.columns = df.columns.get_level_values(0)
df = df[["Open", "High", "Low", "Close", "Volume"]]
df.index.name = "Date"
df.to_csv("sp500_daily.csv")
```

If you get `No module named 'yfinance'`, step 1 went into a different environment than the one the notebook uses: check the kernel shown at the top right of the notebook, and repeat step 1 with the `%pip` option.

This reproduces our file (same 2766 rows, closing prices equal to within 0.001). Data providers can revise adjusted prices later, so tiny differences are possible.

Note: the project proposal names the `^GSPC` index through September 2026. We used SPY through 2025-12-31 instead, and the report states this.

## What the notebook does

1. **Data and features:** log returns; inputs `abs_r` (today's absolute return), `vol5` and `vol20` (5- and 20-day RMS of returns); target = RMS of the next 5 returns.


2. **Split:** chronological, train 2015-2021, validation 2022-2023, test 2024-2025 (last 5 rows of train and validation dropped to avoid overlapping targets). Inputs are standardised with training data only.


3. **Baselines and MLP:** training mean, persistence, MLP grid search on validation data.
4. **ANFIS:** `ANFIS` class (Gaussian membership functions, 8 grid rules, hybrid learning with least squares for the rule coefficients and gradient descent for the Gaussians), gradient check against finite differences, training with early stopping, learning-rate and random-start checks, rule-count experiment (8, 27, 64 rules).


5. **Comparison:** HAR-style linear regression, one-time test scoring, calm vs turbulent days, non-overlapping origins and block bootstrap.


6. **Interpretation:** membership functions, the eight rules, rule weights over time.

## Repository

https://github.com/MobinMohamedAhmed/ANFIS-Volatility-Stock-Forecasting