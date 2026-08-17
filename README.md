# Externally Validated Tabular Foundation Models for Explainable Concrete Compressive Strength Prediction

**Pre-archive reproducibility package (v0.9.0). Do not mint the final Zenodo DOI until the external TabPFN reproducibility check in `docs/REPRODUCIBILITY_NOTE.md` is resolved.**

This repository contains a cleaned, staged version of the analysis code used for the manuscript. It was reconstructed from the authors' working Jupyter notebook by retaining the final analysis path and removing obsolete experimental model blocks, duplicated development cells, notebook outputs, cached prediction reuse, and local Windows-specific workflow dependencies.

## Analysis represented here

The package implements the manuscript sequence:

1. **Data audit and preparation** — D1 model-development source (2171 raw records) and D2 external-validation source (1030 raw records). Stage 1 applies the manuscript data-audit rules and should produce D1 = 1814 records and a non-overlapping external D2 = 375 records.
2. **Internal model screening** — ANN, SVR, XGBoost, LightGBM, TabPFN, and TabICL evaluated with an 80:20 split, five-fold cross-validation, and 30 repeated random splits.
3. **External validation** — TabPFN and TabICL are retrained on the full audited D1 dataset and evaluated on the non-overlapping D2 dataset.
4. **Explainability** — final TabPFN interpretation using Kernel SHAP on all 375 external records, PDP/ICE for the top features, and permutation importance.

The original working notebook remains outside this clean release because it contains historical experiments and duplicate analysis paths.

## Repository structure

```text
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── run_all.py
├── verify_results.py
├── data/
│   ├── README.md
│   └── raw/
├── scripts/
│   ├── 01_prepare_data.py
│   ├── 01b_pearson_correlation_network.py
│   ├── 02_internal_validation.py
│   ├── 03_external_validation.py
│   ├── 04_explainability.py
│   └── 05_export_manuscript_figures.py
├── expected_results/
├── figures/manuscript/
├── results/
└── docs/REPRODUCIBILITY_NOTE.md
```

## 1. Add the input datasets

See `data/README.md`. Place the source CSV files here:

```text
data/raw/D1_2171.csv
data/raw/D2_1030.csv
```

Expected columns:

```text
Cement, BFS, Fly ash, Water, Superplasticizer,
Coarse aggregate, Fine aggregate, Age, Strength
```

Do not publicly redistribute source data until the source-data licenses/terms have been checked.

## 2. Create a Python environment

A Python 3.10 environment is recommended for matching the working analysis setup.

```bash
python -m venv .venv
```

Activate the environment and install dependencies:

```bash
pip install -r requirements.txt
```

For a CUDA installation of PyTorch, follow the installation command appropriate to the local CUDA setup, then install the remaining requirements.

## 3. Reproduce the analysis

Full pipeline (Kernel SHAP may take a long time):

```bash
python run_all.py
```

Quick run without explainability:

```bash
python run_all.py --skip-explainability
```

The external validation stage intentionally retrains TabPFN and TabICL and does not silently reuse cached prediction files.

## 4. Verify against manuscript values

```bash
python verify_results.py
```

Reference values are stored in `expected_results/`. The verifier prints numerical differences rather than hiding them.

## 5. Export vector PDFs for the manuscript

After running all relevant stages:

```bash
python scripts/05_export_manuscript_figures.py
```

This collects the generated vector PDFs under `figures/manuscript/`. Figure 1 (the workflow) is intentionally not generated: it should remain the manually created PowerPoint figure.

## Main manuscript reference results

Internal screening identified TabPFN and TabICL as the strongest models. The manuscript external-validation table reports:

| Model | R² | RMSE (MPa) | MAE (MPa) | MAPE (%) | Within ±20% (%) |
|---|---:|---:|---:|---:|---:|
| TabPFN | 0.9676 | 2.7741 | 1.5928 | 4.6293 | 97.07 |
| TabICL | 0.9581 | 3.1515 | 1.8130 | 4.9246 | 96.80 |

A later fresh TabPFN refit differed only slightly. See `docs/REPRODUCIBILITY_NOTE.md`; this must be reconciled before Zenodo v1.0.0.

## Releasing to GitHub and Zenodo

This package is intentionally marked `0.9.0-prearchive`. Before the public release:

- run the clean pipeline from a fresh environment;
- resolve the TabPFN external-result discrepancy;
- check data redistribution permissions;
- add the final GitHub repository URL to `CITATION.cff` as `repository-code`;
- confirm author metadata and code license;
- tag the verified commit as `v1.0.0`;
- archive that GitHub release in Zenodo and use the resulting DOI in the manuscript's Data and Code Availability statement.

## License

The code package currently includes an MIT License as a proposed software license. Source datasets may be subject to separate terms and are not covered automatically by the software license.
