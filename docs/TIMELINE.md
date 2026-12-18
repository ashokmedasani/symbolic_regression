# Research timeline

The work was done locally and uploaded to this repository on 18 December 2026.
The dates below come from the modification dates of the original files and
the timestamps recorded inside them (tracker session log, run folders and the
performance log). Times are US Central.

| Date | Work | Evidence |
|---|---|---|
| Mid-Aug 2026 | Started the concept study: genetic programming, expression trees, mutation and crossover, non-determinism, failure modes, SR vs. GAM | Notes and tracker, "Started ~mid-August 2026" |
| 27 Aug 2026 | Set up the progress tracker with 12 milestones. Dropped the GAM cross-check and designed multi-run consensus validation (about 30 runs over full data and odd/even splits) | `Symbolic_Regression_Tracker.md`, decisions and session log |
| 1 Sep 2026 | Created the first test dataset with a known formula, `A = X³ + 2Y⁵ + 8Z`, and finalized the research notes | `Data/symbolic_regression_test_data_1.xlsx`, `Symbolic_Regression_Notes.md` |
| 2 Sep 2026 | Created the 5-variable, 120-row blind test dataset | `Data/symbolic_regression_blind_test.xlsx` |
| Sep 2026 | Built the PySR notebook (first in Google Colab): data upload, train/test split, model, metrics, readable equation output | `Code/Symbolic Rgegression.ipynb` |
| 16 Sep 2026 | Set up a local Windows environment with Julia and JupyterLab so runs no longer depend on Colab | `requirements.txt`, `start-local.cmd`, `README-local.md` |
| 21 Sep 2026 | Added the performance logger. Ran three PySR searches: a known-formula run, a setup check, and two full 500-iteration blind-test runs (about 3 minutes each) reaching R² ≈ 0.99999999 with identical equations | `Code/outputs/2026092*`, `Symbolic_Regression_Performance.xlsx` |
| Late Sep to mid-Dec 2026 | Paused for personal reasons | No file changes in this period |
| 18 Dec 2026 | Created this repository. Built SR Studio, a local web app that turns the notebook pipeline into a guided upload, configure, generate code, train and review workflow | Git history from this date |
| 18 Dec 2026 | Added resource logging, baseline models (linear, polynomial, random forest, gplearn), an EDA step, multi-run consensus, a run history dashboard, PDF reports, and physical-law case studies with baseline results | Git history |
