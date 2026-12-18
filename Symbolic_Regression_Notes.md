# Symbolic Regression — Research Notes

*Personal research log, Saint Louis University, under faculty supervision. Started ~mid-August 2026. These notes reflect concepts worked through and self-tested over the first ~1–2 weeks, before any hands-on coding.*

---

## What Symbolic Regression Is

Standard regression methods (like linear regression) assume a fixed shape for the answer and only tune the numbers inside it. Symbolic regression doesn't assume a shape at all — it searches the space of possible mathematical expressions themselves and tries to discover both the *form* of the equation and its constants at the same time. The result is an explicit, readable equation, not a black-box score.

**Origin:** Formalized in the early 1990s by **John Koza** at Stanford, through **Genetic Programming (GP)** — an approach modeled directly on biological evolution. Equations are represented as trees and treated like a population of organisms:

- Start with a population of random, mostly-bad candidate equations.
- Score each one against the real data (how close does it get?).
- Keep the best performers, and build the next generation through **mutation** (small random tweaks to one equation) and **crossover** (splicing pieces of two good equations together).
- Repeat for many generations until the population converges on something that fits well.

**Why it's "non-deterministic":** because the search starts from a random population and uses random mutation/crossover at every step, two people running the same method on the same dataset can land on two different (but equally valid) equations. This is different from linear regression, which has one exact closed-form solution every time.

**Where it's actually used:** most heavily in physics and chemistry, where the goal is to rediscover a real physical law from raw measurements — a well-known project in this space is AI Feynman. It's used far less in everyday industry compared to black-box models, mainly because of computational cost and a dimensionality problem: every additional column in a dataset multiplies the number of variable combinations the search has to test (x, y, xy, xyz, and so on), so the search space grows combinatorially, not just linearly, as more variables are added.

## Symbolic Regression vs. GAM (Generalized Additive Models)

Both are considered "interpretable" alternatives to black-box models, but they give different outputs:

| | GAM | Symbolic Regression |
|---|---|---|
| Output | A curve per input variable, showing that variable's individual effect | One explicit algebraic equation |
| Deterministic? | Yes | No — random search, can vary run to run |

**A validation idea worth keeping**: extract the curve implied by a discovered symbolic regression equation for a given variable, and compare it against the GAM's independently-learned curve for that same variable. If the two shapes agree, that's real evidence the relationship is genuine rather than an artifact of the evolutionary search — a useful cross-check between two different interpretable methods.

## Known Failure Modes

- **Expression bloat** — the search tends to accumulate extra terms that don't improve the fit but survive anyway, producing needlessly long, harder-to-read equations. Controlled with a complexity/parsimony penalty during the search.
- **Concept drift** — the true relationship between inputs and an outcome can shift over time (e.g., a market or customer base changing), so a discovered equation can go stale and needs to be re-run periodically.
- **Overfitting risk** — a "too perfect" fit on training data, especially paired with a long, bloated equation, is a warning sign rather than a good sign. Always check against held-out test data before trusting a result.
- **Dataset choice matters** — the interpretability advantage only holds if the input columns are real, human-meaningful variables (e.g., temperature, price, demand). If the columns are already anonymized/transformed (like PCA components), the resulting equation loses its main selling point, since it would just be a formula written in terms of unlabeled variables.

## Classification / Categorical Outcomes

Symbolic regression is built natively for continuous numeric outcomes. To adapt it for classification (predicting a category rather than a number), the categories are first encoded numerically, and the search is optimized against a classification-style scoring function instead of numeric error — not, as initially assumed, a matter of hard-coding based on answer length.

## Tools

- **gplearn** — scikit-learn-compatible, a good starting point for learning the mechanics.
- **PySR** — the more capable modern library, used for real project work.

Planned learning order: get comfortable with plain `sklearn` linear regression first (train/test split, R²/RMSE) so the evaluation habits are already automatic, then move into gplearn/PySR with a dataset chosen specifically for having real, named variables — not an anonymized dataset like the standard Kaggle credit-card-fraud set, which was considered and set aside for this reason.

---

## Project Idea Growing Out of This Research

The direction this research is headed toward: a lightweight, downloadable tool that runs symbolic regression **locally, on a business's own systems**, rather than requiring them to upload their data to an external server — aimed at organizations that can't share data externally for privacy or compliance reasons.

How it would work, as currently envisioned:
- A business installs the tool locally and loads their own dataset — data never leaves their servers.
- They select their input variables and the target/outcome variable they care about.
- The tool runs the symbolic regression search and returns several candidate equations, including a best-fit option.
- Because business relationships drift over time (the concept-drift problem above), the tool is meant to be **re-run periodically** — weekly or biweekly — as new data comes in, rather than used once and forgotten.

**Example use case (sales forecasting):** a business wants to understand what's driving sales revenue, where the real drivers shift over time — seasonality, changing customer preferences, and shifting buying habits across different product categories. By feeding recent sales data in on a recurring basis (e.g., the last week's data, refreshed weekly or biweekly), the tool would surface an explicit, human-readable equation connecting those factors to revenue — giving the business something they can actually act on for the next cycle, rather than a black-box prediction they have to trust blindly.

This is an early-stage idea, not yet started in code. Next concrete steps: finish the regression/PySR fundamentals above, then prototype against one real dataset before attempting to generalize this into a packaged tool.

---
*Notes reflect a self-testing/Q&A process with an AI tutor, cross-checked concept by concept rather than accepted at face value. Will be updated as hands-on work begins.*

## Test Data
### Symbolic_regression_test_data_1

A=X3+2Y5+8Z