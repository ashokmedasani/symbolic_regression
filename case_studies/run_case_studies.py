"""Run every case study through the same pipeline as the web app.

For each dataset: one tracked PySR run with baselines and a PDF report, then
a multi-run consensus. Everything is saved under runs/ and appears on the
Run history page.

Run from the project folder:
    python case_studies/run_case_studies.py            # 100 iterations, 5 consensus runs
    python case_studies/run_case_studies.py --quick    # 20 iterations, 3 consensus runs
    python case_studies/run_case_studies.py --baselines-only   # no Julia needed
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sr_studio import SRConfig, generate_script, run_experiment, save_run  # noqa: E402
from sr_studio.consensus import run_consensus, save_consensus  # noqa: E402
from sr_studio.report import build_report  # noqa: E402

CASES = {
    "newton_gravitation.csv": (["m1", "m2", "r"], "F", "F = 6.674*m1*m2/r^2"),
    "ideal_gas.csv": (["n_mol", "T_kelvin", "V_litres"], "P_kpa", "P = 8.314*n*T/V"),
    "pendulum_period.csv": (["length_m", "mass_kg"], "period_s", "period = 2.006*sqrt(L)  (mass irrelevant)"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--baselines-only", action="store_true",
                        help="Only fit the baseline models (linear, polynomial, random forest, gplearn).")
    args = parser.parse_args()
    iterations, n_runs = (20, 3) if args.quick else (100, 5)

    data_dir = ROOT / "Data" / "case_studies"
    if not data_dir.exists():
        sys.exit("Run case_studies/generate_datasets.py first.")
    runs_dir = ROOT / "runs"
    config = SRConfig(niterations=iterations)
    all_baselines = []

    for filename, (features, target, truth) in CASES.items():
        df = pd.read_csv(data_dir / filename)
        print(f"\n=== {filename}  (true law: {truth})")
        if args.baselines_only:
            from sklearn.model_selection import train_test_split

            from sr_studio.baselines import run_baselines

            split = train_test_split(df[features], df[target], test_size=config.test_size,
                                     random_state=config.random_state)
            table = run_baselines(*split, operators=config.binary_operators + config.unary_operators,
                                  random_state=config.random_state)
            table["dataset"] = filename
            all_baselines.append(table)
            print(table[["model", "r2", "rmse", "fit_seconds"]].to_string(index=False))
            continue
        result = run_experiment(df, features, target, config)
        script = generate_script(config, f"Data/case_studies/{filename}", features, target)
        folder = save_run(result, config, script, features, target, runs_dir)
        (folder / "report.pdf").write_bytes(build_report(result, config, features, target, filename))
        print(f"Selected: {target} = {result.selected_equation}")
        print(f"Test R2 {result.metrics['r2']:.6f}  (linear {result.baseline_metrics['r2']:.6f})  saved {folder}")

        consensus = run_consensus(df, features, target, config, n_runs=n_runs)
        cfolder = save_consensus(consensus, config, features, target, runs_dir)
        print(f"Consensus ({consensus.agreement:.0%} agreement): {target} = {consensus.consensus_equation}")
        print(consensus.term_support.to_string(index=False))
        print(f"Saved {cfolder}")

    if all_baselines:
        out = Path(__file__).resolve().parent / "baseline_results.csv"
        pd.concat(all_baselines, ignore_index=True).to_csv(out, index=False)
        print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
