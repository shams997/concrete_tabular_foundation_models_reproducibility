# Input data

This directory contains the datasets used for training, internal validation, and independent external validation in the study:

**"Externally Validated Tabular Foundation Models for Explainable Concrete Compressive Strength Prediction"**

## Raw datasets

The raw datasets are provided in:
including:

- `D1_2171.csv` — model-development dataset containing 2171 original records. After preprocessing and quality control, 1814 samples were used for model development and internal validation.

- `D2_1030.csv` — independent external-validation dataset containing 1030 original records. After preprocessing and filtering, 375 samples were retained for external validation.

## Input features

The datasets contain the following input variables:


`Cement, BFS, Fly ash, Water, Superplasticizer, Coarse aggregate, Fine aggregate, Age, Strength`

The prediction target is:
compressive strength

## Data usage

The model-development dataset (D1) was used for training, hyperparameter optimization, and internal evaluation.

The external-validation dataset (D2) was kept independent and was used only for assessing model transferability and generalization performance.

## Data sources

The datasets are derived from previously published concrete compressive-strength databases. Appropriate citations are provided in the associated manuscript.

