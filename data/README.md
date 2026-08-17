# Input data

This repository template does **not** contain the two raw datasets because the raw CSV files were not present in the source notebook upload used to construct this clean package, and redistribution permissions must be checked before public release.

Place these files in `data/raw/` before running the pipeline:

- `D1_2171.csv` — model-development data (2171 raw records), corresponding to the high-performance concrete dataset cited in the manuscript from Imran et al.
- `D2_1030.csv` — external-validation source data (1030 raw records), corresponding to the Yeh concrete compressive-strength database.

Required columns (exact spellings expected by the scripts):

`Cement, BFS, Fly ash, Water, Superplasticizer, Coarse aggregate, Fine aggregate, Age, Strength`

The Stage 1 script reconstructs the audited datasets used in the study. The expected final row counts are D1 = 1814 and D2 = 375.

## Redistribution check before public release

Before putting raw or processed data in a public GitHub/Zenodo record, confirm that the licensing/terms of the source datasets permit redistribution. If redistribution is not permitted, keep this folder as instructions only and provide source citations plus a reconstruction script.
