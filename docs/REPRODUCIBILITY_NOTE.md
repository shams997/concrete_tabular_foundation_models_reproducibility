# Pre-archive reproducibility note

## Status: resolve before Zenodo v1.0.0

The final manuscript reports the external TabPFN performance as:

- R = 0.9837
- R² = 0.9676
- RMSE = 2.7741 MPa
- MAE = 1.5928 MPa
- MAPE = 4.6293%
- within ±20% = 97.07%

A later fresh TabPFN refit logged in the explainability stage of the development notebook produced a numerically very close result:

- R² = 0.9675
- RMSE = 2.7780 MPa
- MAE = 1.5930 MPa
- MAPE = 4.6282%
- within ±20% = 97.0667%

This is scientifically negligible but reproducibility records should be internally consistent. The clean external-validation script therefore **re-trains the models rather than reusing cached prediction files**. Run the clean package in the intended release environment, then either:

1. reproduce the manuscript numbers exactly by freezing the exact software/model environment that generated them, or
2. update the manuscript to the fresh clean-run numbers and regenerate the affected external figures/tables.

Do not mint the final Zenodo DOI until this check is closed.
