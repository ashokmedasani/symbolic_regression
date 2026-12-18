# Symbolic Regression — Progress Tracker

Companion to `Symbolic_Regression_Notes.md`. Notes = what I've learned. Tracker = where I am, what's next, what's still open.

**Started:** ~mid-August 2026 · **Status:** concept phase complete, no code yet
**Last updated:** 2026-08-27

---

## Milestones

| # | Milestone | Status | Target | Done |
|---|---|---|---|---|
| 1 | Core concepts: GP, trees, mutation/crossover, non-determinism | ✅ Done | — | ~Aug 2026 |
| 2 | Failure modes: bloat, drift, overfitting, dataset choice | ✅ Done | — | ~Aug 2026 |
| 3 | SR vs. GAM comparison + cross-validation idea | ✅ Done | — | ~Aug 2026 |
| 4 | sklearn linear regression fundamentals (train/test split, R², RMSE) | ⬜ Not started | | |
| 5 | Pick a dataset with real, named variables (no PCA/anonymized cols) | ⬜ Not started | | |
| 6 | First gplearn run end-to-end on that dataset | ⬜ Not started | | |
| 7 | Same dataset in PySR; compare equations + runtime | ⬜ Not started | | |
| 8 | Consensus harness: N runs → pool equations → cluster by structure → pick one | ⬜ Not started | | |
| 9 | Parsimony/complexity penalty tuning — measure bloat vs. fit tradeoff | ⬜ Not started | | |
| 10 | Classification adaptation: encode categories, custom scoring function | ⬜ Not started | | |
| 11 | Prototype: local-only SR tool on one real dataset | ⬜ Not started | | |
| 12 | Generalize prototype into packaged/downloadable tool | ⬜ Not started | | |

Status key: ⬜ not started · 🔄 in progress · ✅ done · ⏸️ parked

---

## Current Focus

**Now:** Milestone 4 — sklearn regression fundamentals, so evaluation habits (train/test split, R²/RMSE) are automatic before the SR search adds its own complexity.

**Next up:** Milestone 5 — dataset selection. Constraint already decided: columns must be human-meaningful. Kaggle credit-card-fraud set considered and rejected (anonymized PCA components kill the interpretability payoff).

**Blocked on:** nothing.

---

## Open Questions

*Note (2026-08-27): the selection-strategy questions below are deliberately parked. Decision is to run the model first and let the actual equations show what the right comparison method is, rather than settling it on paper. Revisit after the first real runs.*

- [ ] Which dataset for the first real run? Needs named variables + enough rows + a continuous target. (Sales/retail data fits the eventual use case best.)
- [ ] How many variables before the combinatorial blowup makes runs impractical on a laptop? Worth finding the practical ceiling empirically.
- [ ] What's the right parsimony penalty setting — is there a defensible default, or is it per-dataset tuning every time?
- [ ] **Define "similar structure" concretely** — sympy-canonicalized skeleton (constants → placeholder) for exact grouping, or prediction-correlation clustering for functional grouping? Probably both.
- [ ] Odd/even split is intended for time-ordered data specifically — it keeps both halves spanning the full date range and seeing the whole seasonal cycle. Tradeoff: representative, but the halves aren't independent. Revisit once there's real output to compare.
- [ ] Where does the held-out test set come from? Picking the best of ~30 by score on data any of them saw will favor the most overfit one
- [ ] Per run, take PySR's single selected equation or pool the whole Pareto front? Pooling gives far more candidates for free
- [ ] Final selection rule: largest structural cluster → best held-out member → refit constants on full training data?
- [ ] Baseline floor to replace what GAM was providing — compare final equation's held-out score against linear regression and a gradient-boosted tree
- [ ] Re-run cadence for concept drift: is weekly/biweekly a guess, or can drift be detected and trigger a re-run automatically?
- [ ] Classification scoring: which specific fitness function, and does gplearn support a custom one or does that require PySR?
- [ ] For the local tool — how much compute does a realistic business dataset need? Does "runs on their own machine" hold up, or does it need a GPU?

---

## Decisions Log

| Date | Decision | Reason |
|---|---|---|
| ~Aug 2026 | Learn gplearn first, PySR for real work | gplearn is sklearn-compatible — easier to see the mechanics |
| ~Aug 2026 | Rejected the Kaggle credit-card-fraud dataset | PCA-anonymized columns → equation would be uninterpretable, defeating the point |
| ~Aug 2026 | Linear regression fundamentals before SR | Evaluation discipline first, search complexity second |
| ~Aug 2026 | Tool concept: local-only execution | Target users are orgs that can't send data to an external server |
| 2026-08-27 | **Dropped the GAM cross-check** | A GAM's fitted curve for a feature changes whenever another feature is added — not a stable reference to validate against |
| 2026-08-27 | **Replaced it with multi-run consensus** | ~10 runs on full data, then ~10 each on an odd-row / even-row split → ~30 equations; agreement across runs becomes the validation signal |
| 2026-08-27 | Tool UX is tiered | First 10 runs return quickly; the split-based runs are opt-in for users willing to wait longer |

---

## Session Log

Append a line per working session: date, what I did, what changed.

| Date | Did | Outcome / next |
|---|---|---|
| ~Aug 2026 (wk 1–2) | Concept study via AI-tutor Q&A, cross-checked point by point | Notes file written; no code yet |
| 2026-08-27 | Set up this tracker | Next: sklearn regression fundamentals |
| 2026-08-27 | Reworked validation strategy: GAM out, multi-run consensus in | Open questions added on split design, held-out set, and structure comparison |
