"""Generate case-study datasets from known physical laws, with named variables.

Because the true equation is known, these test whether symbolic regression
recovers real structure (and ignores an irrelevant variable), which a
synthetic random formula cannot show as convincingly.

Run from the project folder:  python case_studies/generate_datasets.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "Data" / "case_studies"
ROWS = 200
NOISE = 0.01  # 1% multiplicative Gaussian noise, like a careful measurement
SEED = 2026


def noisy(rng, values):
    return values * (1 + NOISE * rng.standard_normal(len(values)))


def main():
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Newton's law of gravitation, in scaled units: F = 6.674 * m1 * m2 / r^2
    m1 = rng.uniform(1, 10, ROWS)
    m2 = rng.uniform(1, 10, ROWS)
    r = rng.uniform(1, 5, ROWS)
    pd.DataFrame({"m1": m1, "m2": m2, "r": r, "F": noisy(rng, 6.674 * m1 * m2 / r**2)}).to_csv(
        OUT / "newton_gravitation.csv", index=False)

    # 2. Ideal gas law: P = n * R * T / V, R = 8.314 J/(mol K); P in kPa with V in litres
    n = rng.uniform(0.5, 5, ROWS)
    T = rng.uniform(250, 450, ROWS)
    V = rng.uniform(5, 50, ROWS)
    pd.DataFrame({"n_mol": n, "T_kelvin": T, "V_litres": V, "P_kpa": noisy(rng, 8.314 * n * T / V)}).to_csv(
        OUT / "ideal_gas.csv", index=False)

    # 3. Simple pendulum: period = 2*pi*sqrt(L/g). Mass is included but has no effect,
    #    so a good search should leave it out of the equation.
    L = rng.uniform(0.1, 3, ROWS)
    mass = rng.uniform(0.1, 5, ROWS)
    pd.DataFrame({"length_m": L, "mass_kg": mass,
                  "period_s": noisy(rng, 2 * np.pi * np.sqrt(L / 9.81))}).to_csv(
        OUT / "pendulum_period.csv", index=False)

    print(f"Wrote 3 datasets to {OUT}")


if __name__ == "__main__":
    main()
