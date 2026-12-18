# Symbolic Regression Research

Master's research at Saint Louis University, under faculty supervision, on
**symbolic regression**: searching the space of mathematical expressions to
discover an explicit, readable equation that explains a dataset, rather than
fitting a black-box model.

> **About this repository.** The research was carried out locally on my own
> machine starting in August 2026. This repository was created and the work
> uploaded on **18 December 2026**; all commit dates are the real upload dates.
> What was done when is documented in [docs/TIMELINE.md](docs/TIMELINE.md),
> based on the modification dates of the original files.

## Highlights

- **Concept study**: genetic programming, expression trees, mutation and
  crossover, non-determinism, and the main failure modes (expression bloat,
  overfitting, concept drift, uninterpretable inputs).
  See [Symbolic_Regression_Notes.md](Symbolic_Regression_Notes.md).
- **Validation design**: dropped a GAM cross-check (unstable reference when
  features change) in favour of **multi-run consensus**: about 30 runs across
  the full data and odd/even row splits, with agreement between runs as the
  validation signal. See [Symbolic_Regression_Tracker.md](Symbolic_Regression_Tracker.md).
- **Working PySR pipeline** ([notebook](Code/Symbolic%20Rgegression.ipynb)):
  train/test split, a 500-iteration search, MAE/RMSE/R² on held-out data,
  a readable-equation printer, and a privacy-preserving performance logger
  that records only aggregate timing and resource figures.
- **First results (21 Sep 2026)** on a 5-variable, 120-row blind test set:

  | Metric (24 held-out rows) | Value |
  |---|---|
  | R² | 0.99999999 |
  | RMSE | 0.0176 |
  | MAE | 0.0149 |

  Discovered structure: roughly `A ≈ 3·X1² + 4·X4·X5 + small log terms + 0.28·X2`.
  Two full runs with the same seed produced identical equations, confirming
  the setup is reproducible. On the known-formula dataset
  (`A = X³ + 2Y⁵ + 8Z`) the search recovered the `X³` and `8Z` terms but not a
  clean `2Y⁵`, which motivates the consensus and parsimony work below.
- **Baselines on the blind test** (same split, computed 18 Dec 2026): linear
  regression R² 0.955, random forest 0.936, gplearn 0.977, degree-2
  polynomial 0.999994. PySR's 0.99999999 beats all of them; the strong
  polynomial score fits the `X1²` and `X4·X5` structure PySR found.
  Exploratory analysis shows `X2` and `X3` have almost no correlation with
  the target, so PySR's small log terms in those variables are candidates
  for spurious structure that consensus runs should confirm or reject.
- **Physical-law case studies** with named variables (gravitation, ideal gas,
  pendulum with an irrelevant mass column). Standard models reach R² 0.53 to
  0.97 on the laws with division, while gplearn reaches 0.998 but with
  heavily bloated equations. See [case_studies/](case_studies/README.md).
- **SR Studio web app**: a local web interface over the same pipeline.

## SR Studio: the web app

Upload a clean dataset, choose the target and predictors, pick every PySR
setting (binary and unary operators, exponent constraints, max equation size,
parsimony, iterations, populations, test split, seed, determinism,
parallelism, time limit), review the **generated Python script**, then train
and inspect the results.

| Step | What it gives you |
|---|---|
| Explore | Pearson and Spearman correlations (with a non-linearity hint), distributions, target scatter plots, IQR outliers, operator hints |
| Train | Selected equation, held-out R²/RMSE/MAE, predicted-vs-actual plot, Pareto front, all candidate equations |
| Baselines | Linear, degree-2 polynomial, random forest and gplearn on the same split |
| Resources | Wall time, CPU time and utilisation, peak RAM for every run |
| Report | One-click 3-page PDF of the run |
| Consensus | Repeated searches over seeds (and odd/even row halves), structures with constants replaced by `C`, term support, consensus equation |
| Run history | A separate page comparing every saved run: accuracy vs. complexity, compute cost, and a settings diff between two runs |

Every run is saved to `runs/<timestamp>/` (script, settings, metrics,
equations, baselines, resources, report), so each experiment can be
reproduced. Data stays on the local machine.

### Run it on Windows

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then double-click `start-app.cmd`, or run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

The first PySR import downloads and configures Julia, which takes a few
minutes and needs internet access. Use fewer iterations for a quick check.

### Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests
```

The tests use a stand-in regressor, so they run without Julia.

## Repository layout

```
app/app.py                     SR Studio main page (Streamlit)
app/pages/1_Run_history.py     Run comparison dashboard
src/sr_studio/                 config, data checks, EDA, code generation, training,
                               baselines, consensus, resource monitor, PDF report, history
case_studies/                  Physical-law datasets: generator, runner, results
tests/                         Unit tests (run without Julia)
Code/Symbolic Rgegression.ipynb  Original research notebook with Sep 21 results
Data/                          Test datasets (known formula, blind test, case studies)
docs/TIMELINE.md               What was done when, from the file dates
Symbolic_Regression_Notes.md   Research notes
Symbolic_Regression_Tracker.md Milestones, decisions and open questions
Symbolic_Regression_Performance.xlsx  Aggregate performance log of the runs
```

## Roadmap

1. Run PySR on the case studies and the consensus on the blind test.
2. Parsimony tuning: measure the bloat vs. fit trade-off.
3. Consensus over whole Pareto fronts, and functional (prediction-correlation)
   clustering alongside structural grouping.
4. A real business dataset with named variables (sales/retail).
5. Classification adaptation with a custom scoring function.
6. Distributed training: first across local machines, then cloud workers,
   sized using the resource logs collected for every run.
