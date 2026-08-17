"""Compare generated outputs against manuscript reference values.

This script intentionally reports numerical differences instead of silently accepting them.
The repository contains a known small TabPFN external-refit discrepancy that must be reconciled
before minting the final Zenodo DOI.
"""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
EXP = ROOT / "expected_results"


def report(label, got, expected):
    diff = float(got) - float(expected)
    print(f"{label:34s} got={float(got):.6f}  expected={float(expected):.6f}  diff={diff:+.6f}")


def main():
    print("MANUSCRIPT REPRODUCIBILITY CHECK")
    print("=" * 88)

    d1 = ROOT / "results/01_data_preparation/Clean_Datasets/D1_clean_for_modeling.csv"
    d2 = ROOT / "results/01_data_preparation/Clean_Datasets/D2_external_clean_nonoverlapping.csv"
    if d1.exists():
        print(f"D1 final rows: {len(pd.read_csv(d1))} (expected 1814)")
    else:
        print("D1 cleaned dataset not found; run 01_prepare_data.py")
    if d2.exists():
        print(f"D2 final rows: {len(pd.read_csv(d2))} (expected 375)")
    else:
        print("D2 cleaned dataset not found; run 01_prepare_data.py")

    # External validation table from clean Stage 3
    candidates = list((ROOT / "results/03_external_validation").rglob("Table_3A_External_D2_Validation_Results_TabPFN_TabICL_Only.csv"))
    if not candidates:
        print("\nExternal validation output not found; run 03_external_validation.py")
        return

    got = pd.read_csv(candidates[0])
    expected = pd.read_csv(EXP / "external_validation_manuscript.csv")
    print("\nExternal validation vs manuscript values")
    print("-" * 88)
    for model in ['TabPFN','TabICL']:
        g = got.loc[got['Model'].eq(model)].iloc[0]
        e = expected.loc[expected['Model'].eq(model)].iloc[0]
        for out_col, exp_col in [('R','R'),('R2','R2'),('RMSE','RMSE_MPa'),('MAE','MAE_MPa'),('MAPE_%','MAPE_percent'),('Within_20_%','Within20_percent')]:
            report(f"{model} {out_col}", g[out_col], e[exp_col])

    print("\nIMPORTANT: do not mint the final Zenodo DOI until the fresh clean run and the manuscript are numerically reconciled.")

if __name__ == '__main__':
    main()
