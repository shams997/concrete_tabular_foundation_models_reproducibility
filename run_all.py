#!/usr/bin/env python
"""Run the manuscript analysis stages in order.

By default all stages are run, including Kernel SHAP, which can take a long time.
Use --skip-explainability for a quicker validation of data, internal models, and external models.
"""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(script: str):
    path = ROOT / "scripts" / script
    print("\n" + "=" * 88)
    print(f"RUNNING {path.name}")
    print("=" * 88)
    subprocess.run([sys.executable, str(path)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-explainability", action="store_true",
                        help="Skip Kernel SHAP/PDP-ICE/permutation-importance stage.")
    args = parser.parse_args()

    run("01_prepare_data.py")
    run("01b_pearson_correlation_network.py")
    run("02_internal_validation.py")
    run("03_external_validation.py")
    if not args.skip_explainability:
        run("04_explainability.py")

    print("\nAnalysis pipeline completed.")
    print("Run `python verify_results.py` to compare outputs with manuscript values.")


if __name__ == "__main__":
    main()
