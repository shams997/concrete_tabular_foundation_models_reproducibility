# Externally Validated Tabular Foundation Models for Explainable Concrete Compressive Strength Prediction

This repository contains the datasets, computational workflow, source codes, and generated results supporting the study:

**"Externally Validated Tabular Foundation Models for Explainable Concrete Compressive Strength Prediction"**

The repository provides a reproducible framework for predicting concrete compressive strength using conventional machine learning models and tabular foundation models, including internal validation, independent external validation, and explainability analysis.

## Repository Contents

### Data

The `data/` directory contains:

- Model-development dataset
- Independent external validation dataset
- Processed datasets used for model training and evaluation

### Computational Workflow

The `scripts/` directory contains the complete computational pipeline:

- Data preprocessing
- Exploratory data analysis
- Feature correlation analysis
- Model training
- Internal validation
- External validation
- Model explainability analysis

### Machine Learning Models

The implemented models include:

- Artificial Neural Network (ANN)
- Support Vector Regression (SVR)
- Extreme Gradient Boosting (XGBoost)
- Light Gradient Boosting Machine (LightGBM)
- TabPFN
- TabICL

### Validation Strategy

The workflow includes:

- Internal validation using repeated random train-test splits
- Independent external validation using a separate dataset
- Performance evaluation using statistical metrics

### Explainability Analysis

The final model interpretation includes:

- SHAP analysis
- Partial Dependence Plots (PDP)
- Individual Conditional Expectation (ICE)
- Permutation importance

## Reproducibility

Install the required dependencies:

```bash
pip install -r requirements.txt
