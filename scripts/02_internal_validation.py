# ============================================================
# PAPER STEP 2:
# SELECTED BASELINES + TABPFN + TABICL
#
# Included models:
# ANN, SVR, XGBoost, LightGBM, TabPFN, TabICL
#
# Excluded models:
# MLP, Random Forest, CatBoost, TabNet
#
# Outputs:
# 1. 80:20 train/test results
# 2. 5-fold CV results
# 3. 30 repeated split stability results
# 4. Integrated model-selection table
# 5. Individual prediction plots
# 6. Combined 3 x 2 prediction plot
# 7. Separate publication-ready bar plots for:
#    80:20 split, 5-fold CV, and 30 repeated validation
#    Each bar plot contains R2, RMSE, and MAE panels
#
# Input:
# PAPER_STEP_1_DATA_DESCRIPTION_RESULTS_FINAL_NO_TITLES/
# └── Clean_Datasets/
#     └── D1_clean_for_modeling.csv
#
# Output:
# PAPER_STEP_2_SELECTED_MODELS_3X2_PLOTS_AND_BAR_COMPARISON/
# ============================================================


# ============================================================
# 1. IMPORTS
# ============================================================

import os
import warnings
warnings.filterwarnings("ignore")

os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "true")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import norm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from sklearn.model_selection import train_test_split, KFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR

try:
    import torch
except Exception:
    torch = None


# ============================================================
# 2. OPTIONAL MODEL PACKAGES
# ============================================================

HAS_XGB = True
HAS_LGBM = True
HAS_TABPFN = True
HAS_TABICL = True

try:
    from xgboost import XGBRegressor
except Exception:
    HAS_XGB = False

try:
    from lightgbm import LGBMRegressor
except Exception:
    HAS_LGBM = False

try:
    from tabpfn import TabPFNRegressor
except Exception:
    HAS_TABPFN = False

try:
    from tabicl import TabICLRegressor
except Exception:
    HAS_TABICL = False


# ============================================================
# 3. CONFIGURATION
# ============================================================

STEP1_OUTPUT_DIR = "results/01_data_preparation"
INPUT_DIR = os.path.join(STEP1_OUTPUT_DIR, "Clean_Datasets")
D1_PATH = os.path.join(INPUT_DIR, "D1_clean_for_modeling.csv")

OUTPUT_DIR = "results/02_internal_validation"

TABLE_DIR = os.path.join(OUTPUT_DIR, "Tables")
PRED_DIR = os.path.join(OUTPUT_DIR, "Predictions")
FIG_INDIVIDUAL_DIR = os.path.join(OUTPUT_DIR, "Figures_Individual_Prediction")
FIG_COMBINED_DIR = os.path.join(OUTPUT_DIR, "Figures_Combined_Prediction")
FIG_BAR_DIR = os.path.join(OUTPUT_DIR, "Figures_Bar_Comparison")

for folder in [
    OUTPUT_DIR,
    TABLE_DIR,
    PRED_DIR,
    FIG_INDIVIDUAL_DIR,
    FIG_COMBINED_DIR,
    FIG_BAR_DIR
]:
    os.makedirs(folder, exist_ok=True)

TARGET = "Strength"

FEATURES = [
    "Cement",
    "BFS",
    "Fly ash",
    "Water",
    "Superplasticizer",
    "Coarse aggregate",
    "Fine aggregate",
    "Age"
]

ALL_COLUMNS = FEATURES + [TARGET]

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
N_REPEATS = 30

RUN_8020_SPLIT = True
RUN_5FOLD_CV = True
RUN_30_REPEATED_SPLITS = True

DEVICE = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
print("Using device:", DEVICE)


# ============================================================
# 4. MODELS
# ============================================================

MODEL_ORDER = [
    "ANN",
    "SVR",
    "XGBoost",
    "LightGBM",
    "TabPFN",
    "TabICL"
]

PANEL_LABELS = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

DISPLAY_NAMES = {
    "ANN": "ANN",
    "SVR": "SVR",
    "XGBoost": "XGBoost",
    "LightGBM": "LightGBM",
    "TabPFN": "TabPFN",
    "TabICL": "TabICL"
}

# Prediction-plot model names: all red as requested
MODEL_TEXT_COLORS = {
    "ANN": "#E53E3E",
    "SVR": "#E53E3E",
    "XGBoost": "#E53E3E",
    "LightGBM": "#E53E3E",
    "TabPFN": "#E53E3E",
    "TabICL": "#E53E3E"
}

# Bar-plot colors: publication-ready scheme
# Reference-like colors are retained for XGBoost, TabPFN, and TabICL.
# The remaining three models use complementary clean colors.
BAR_COLORS = {
    "ANN": "#8E6BBE",        # muted purple
    "SVR": "#4C78A8",        # clean blue
    "XGBoost": "#2A9D8F",    # teal/green, reference-like
    "LightGBM": "#D4A72C",   # mustard/golden
    "TabPFN": "#E76F51",     # salmon/orange, reference-like
    "TabICL": "#2B62B9"      # strong blue, reference-like
}

# Scatter/error-histogram color scheme
COLOR_SCHEMES = {
    1: {
        "test_face": "#003366",
        "test_edge": "#D32F2F",
        "test_hist": "#A0C4FF",
        "test_curve": "#003366",
        "band": "#E67E22"
    }
}

SCHEME_ID = 1


# ============================================================
# 5. MATPLOTLIB STYLE
# ============================================================

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.linewidth": 1.0,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False
})


# ============================================================
# 6. LOAD DATA
# ============================================================

if not os.path.exists(D1_PATH):
    raise FileNotFoundError(
        f"Could not find clean D1 dataset at:\n{D1_PATH}\n\n"
        "Please check the Step 1 output folder."
    )

D1 = pd.read_csv(D1_PATH)
D1.columns = D1.columns.str.strip()

missing_cols = [c for c in ALL_COLUMNS if c not in D1.columns]
if missing_cols:
    raise ValueError(f"Missing required columns in clean dataset: {missing_cols}")

D1 = D1[ALL_COLUMNS].copy()
D1 = D1.replace([np.inf, -np.inf], np.nan)
D1 = D1.dropna(subset=ALL_COLUMNS).reset_index(drop=True)

X = D1[FEATURES].copy()
y = D1[TARGET].copy()

print("\n" + "=" * 100)
print("LOADED CLEAN D1 DATASET")
print("=" * 100)
print("D1 shape:", D1.shape)
print("Features:", FEATURES)
print("Target:", TARGET)


# ============================================================
# 7. METRICS
# ============================================================

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    eps = 1e-8

    return float(
        np.mean(
            np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), eps))
        ) * 100
    )


def bias(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    return float(np.mean(y_pred - y_true))


def within_percent(y_true, y_pred, percent=20):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    denom = np.maximum(np.abs(y_true), 1e-8)
    rel_error = np.abs((y_true - y_pred) / denom) * 100

    return float(np.mean(rel_error <= percent) * 100)


def corr_r(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return np.nan

    return float(np.corrcoef(y_true, y_pred)[0, 1])


def calculate_metrics(y_true, y_pred):
    return {
        "R": corr_r(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
        "Bias": bias(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MAPE_%": mape(y_true, y_pred),
        "Within_20_%": within_percent(y_true, y_pred, 20)
    }


# ============================================================
# 8. PREPROCESSING
# ============================================================

def fit_preprocess(X_train_df):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_imp = imputer.fit_transform(X_train_df)
    X_train_scaled = scaler.fit_transform(X_train_imp)

    return imputer, scaler, X_train_scaled


def apply_preprocess(X_df, imputer, scaler):
    X_imp = imputer.transform(X_df)
    X_scaled = scaler.transform(X_imp)

    return X_scaled


# ============================================================
# 9. MODEL BUILDERS
# ============================================================

def build_model(model_name, random_state=42):

    if model_name == "ANN":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                alpha=5e-4,
                learning_rate_init=8e-4,
                max_iter=3000,
                early_stopping=True,
                validation_fraction=0.10,
                n_iter_no_change=80,
                random_state=random_state
            ))
        ])

    if model_name == "SVR":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVR(
                kernel="rbf",
                C=100,
                gamma="scale",
                epsilon=0.10
            ))
        ])

    if model_name == "XGBoost":
        if not HAS_XGB:
            raise ImportError("xgboost is not installed. Install using: pip install xgboost")

        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBRegressor(
                n_estimators=800,
                max_depth=4,
                learning_rate=0.035,
                subsample=0.90,
                colsample_bytree=0.90,
                reg_alpha=0.0,
                reg_lambda=1.0,
                objective="reg:squarederror",
                random_state=random_state,
                n_jobs=-1
            ))
        ])

    if model_name == "LightGBM":
        if not HAS_LGBM:
            raise ImportError("lightgbm is not installed. Install using: pip install lightgbm")

        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", LGBMRegressor(
                n_estimators=800,
                learning_rate=0.035,
                num_leaves=31,
                max_depth=-1,
                subsample=0.90,
                colsample_bytree=0.90,
                random_state=random_state,
                n_jobs=-1,
                verbose=-1
            ))
        ])

    if model_name == "TabPFN":
        if not HAS_TABPFN:
            raise ImportError("tabpfn is not installed. Install using: pip install tabpfn")

        try:
            return TabPFNRegressor(device=DEVICE, random_state=random_state)
        except TypeError:
            try:
                return TabPFNRegressor(device=DEVICE)
            except TypeError:
                return TabPFNRegressor()

    if model_name == "TabICL":
        if not HAS_TABICL:
            raise ImportError("tabicl is not installed. Install using: pip install tabicl")

        try:
            return TabICLRegressor(
                device=DEVICE,
                n_estimators=8,
                random_state=random_state,
                verbose=False
            )
        except TypeError:
            try:
                return TabICLRegressor(
                    n_estimators=8,
                    random_state=random_state,
                    verbose=False
                )
            except TypeError:
                return TabICLRegressor()

    raise ValueError(f"Unknown model name: {model_name}")


# ============================================================
# 10. FIT AND PREDICT
# ============================================================

def fit_model(model_name, X_train_df, y_train, random_state=42):

    if model_name in ["ANN", "SVR", "XGBoost", "LightGBM"]:
        model = build_model(model_name, random_state=random_state)
        model.fit(X_train_df, y_train)

        return {
            "model_name": model_name,
            "model": model,
            "type": "pipeline"
        }

    if model_name in ["TabPFN", "TabICL"]:
        imputer, scaler, X_train_scaled = fit_preprocess(X_train_df)

        model = build_model(model_name, random_state=random_state)
        model.fit(X_train_scaled, np.asarray(y_train).reshape(-1))

        return {
            "model_name": model_name,
            "model": model,
            "imputer": imputer,
            "scaler": scaler,
            "type": "tabular_foundation"
        }

    raise ValueError(f"Unknown model name: {model_name}")


def predict_model(fitted, X_df):

    if fitted["type"] == "pipeline":
        return np.asarray(fitted["model"].predict(X_df)).reshape(-1)

    if fitted["type"] == "tabular_foundation":
        X_scaled = apply_preprocess(
            X_df,
            fitted["imputer"],
            fitted["scaler"]
        )

        return np.asarray(fitted["model"].predict(X_scaled)).reshape(-1)

    raise ValueError("Unknown fitted model type.")


# ============================================================
# 11. EVALUATION FUNCTIONS
# ============================================================

def run_8020_split(model_name, X, y):

    print("\n" + "-" * 100)
    print(f"80:20 RANDOM SPLIT: {model_name}")
    print("-" * 100)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    fitted = fit_model(
        model_name=model_name,
        X_train_df=X_train,
        y_train=y_train,
        random_state=RANDOM_STATE
    )

    y_train_pred = predict_model(fitted, X_train)
    y_test_pred = predict_model(fitted, X_test)

    train_metrics = calculate_metrics(y_train, y_train_pred)
    test_metrics = calculate_metrics(y_test, y_test_pred)

    result_row = {
        "Model": model_name,

        "Train_R": train_metrics["R"],
        "Train_R2": train_metrics["R2"],
        "Train_Bias": train_metrics["Bias"],
        "Train_RMSE": train_metrics["RMSE"],
        "Train_MAE": train_metrics["MAE"],
        "Train_MAPE_%": train_metrics["MAPE_%"],
        "Train_Within_20_%": train_metrics["Within_20_%"],

        "Test_R": test_metrics["R"],
        "Test_R2": test_metrics["R2"],
        "Test_Bias": test_metrics["Bias"],
        "Test_RMSE": test_metrics["RMSE"],
        "Test_MAE": test_metrics["MAE"],
        "Test_MAPE_%": test_metrics["MAPE_%"],
        "Test_Within_20_%": test_metrics["Within_20_%"],

        "R2_Gap": train_metrics["R2"] - test_metrics["R2"],
        "RMSE_Gap": test_metrics["RMSE"] - train_metrics["RMSE"]
    }

    pred_train = pd.DataFrame({
        "Model": model_name,
        "Set": "Train",
        "Actual": np.asarray(y_train),
        "Predicted": y_train_pred,
        "Residual": np.asarray(y_train) - y_train_pred,
        "Absolute_Error": np.abs(np.asarray(y_train) - y_train_pred)
    })

    pred_test = pd.DataFrame({
        "Model": model_name,
        "Set": "Test",
        "Actual": np.asarray(y_test),
        "Predicted": y_test_pred,
        "Residual": np.asarray(y_test) - y_test_pred,
        "Absolute_Error": np.abs(np.asarray(y_test) - y_test_pred)
    })

    long_pred_df = pd.concat(
        [pred_train, pred_test],
        ignore_index=True
    )

    plot_data = {
        "model_name": model_name,
        "y_test_true": np.asarray(y_test),
        "y_test_pred": np.asarray(y_test_pred)
    }

    print(pd.DataFrame([result_row]).round(4))

    return result_row, long_pred_df, plot_data


def run_5fold_cv(model_name, X, y):

    print("\n" + "-" * 100)
    print(f"5-FOLD CROSS-VALIDATION: {model_name}")
    print("-" * 100)

    kf = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    fold_rows = []

    for fold, (train_idx, valid_idx) in enumerate(kf.split(X), start=1):

        X_train_fold = X.iloc[train_idx]
        X_valid_fold = X.iloc[valid_idx]

        y_train_fold = y.iloc[train_idx]
        y_valid_fold = y.iloc[valid_idx]

        fitted = fit_model(
            model_name=model_name,
            X_train_df=X_train_fold,
            y_train=y_train_fold,
            random_state=RANDOM_STATE + fold
        )

        y_valid_pred = predict_model(fitted, X_valid_fold)

        metrics = calculate_metrics(y_valid_fold, y_valid_pred)

        row = {
            "Model": model_name,
            "Fold": fold,
            "R": metrics["R"],
            "R2": metrics["R2"],
            "Bias": metrics["Bias"],
            "RMSE": metrics["RMSE"],
            "MAE": metrics["MAE"],
            "MAPE_%": metrics["MAPE_%"],
            "Within_20_%": metrics["Within_20_%"]
        }

        fold_rows.append(row)

        print(
            f"Fold {fold}: "
            f"R={metrics['R']:.4f}, "
            f"R2={metrics['R2']:.4f}, "
            f"RMSE={metrics['RMSE']:.4f}, "
            f"MAE={metrics['MAE']:.4f}, "
            f"MAPE={metrics['MAPE_%']:.4f}%"
        )

    fold_df = pd.DataFrame(fold_rows)

    summary = {
        "Model": model_name,

        "CV_R_mean": fold_df["R"].mean(),
        "CV_R_std": fold_df["R"].std(),

        "CV_R2_mean": fold_df["R2"].mean(),
        "CV_R2_std": fold_df["R2"].std(),

        "CV_Bias_mean": fold_df["Bias"].mean(),
        "CV_Bias_std": fold_df["Bias"].std(),

        "CV_RMSE_mean": fold_df["RMSE"].mean(),
        "CV_RMSE_std": fold_df["RMSE"].std(),

        "CV_MAE_mean": fold_df["MAE"].mean(),
        "CV_MAE_std": fold_df["MAE"].std(),

        "CV_MAPE_mean_%": fold_df["MAPE_%"].mean(),
        "CV_MAPE_std_%": fold_df["MAPE_%"].std(),

        "CV_Within_20_mean_%": fold_df["Within_20_%"].mean(),
        "CV_Within_20_std_%": fold_df["Within_20_%"].std()
    }

    return summary, fold_df


def run_30_repeated_splits(model_name, X, y):

    print("\n" + "-" * 100)
    print(f"30 REPEATED 80:20 SPLITS: {model_name}")
    print("-" * 100)

    rows = []

    for repeat in range(1, N_REPEATS + 1):

        seed = RANDOM_STATE + repeat

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=seed
        )

        fitted = fit_model(
            model_name=model_name,
            X_train_df=X_train,
            y_train=y_train,
            random_state=seed
        )

        y_pred = predict_model(fitted, X_test)

        metrics = calculate_metrics(y_test, y_pred)

        row = {
            "Model": model_name,
            "Repeat": repeat,
            "Random_State": seed,
            "R": metrics["R"],
            "R2": metrics["R2"],
            "Bias": metrics["Bias"],
            "RMSE": metrics["RMSE"],
            "MAE": metrics["MAE"],
            "MAPE_%": metrics["MAPE_%"],
            "Within_20_%": metrics["Within_20_%"]
        }

        rows.append(row)

        print(
            f"Repeat {repeat:02d}: "
            f"R={metrics['R']:.4f}, "
            f"R2={metrics['R2']:.4f}, "
            f"RMSE={metrics['RMSE']:.4f}, "
            f"MAE={metrics['MAE']:.4f}, "
            f"MAPE={metrics['MAPE_%']:.4f}%"
        )

    repeat_df = pd.DataFrame(rows)

    summary = {
        "Model": model_name,

        "Repeated_R_mean": repeat_df["R"].mean(),
        "Repeated_R_std": repeat_df["R"].std(),

        "Repeated_R2_mean": repeat_df["R2"].mean(),
        "Repeated_R2_std": repeat_df["R2"].std(),

        "Repeated_Bias_mean": repeat_df["Bias"].mean(),
        "Repeated_Bias_std": repeat_df["Bias"].std(),

        "Repeated_RMSE_mean": repeat_df["RMSE"].mean(),
        "Repeated_RMSE_std": repeat_df["RMSE"].std(),

        "Repeated_MAE_mean": repeat_df["MAE"].mean(),
        "Repeated_MAE_std": repeat_df["MAE"].std(),

        "Repeated_MAPE_mean_%": repeat_df["MAPE_%"].mean(),
        "Repeated_MAPE_std_%": repeat_df["MAPE_%"].std(),

        "Repeated_Within_20_mean_%": repeat_df["Within_20_%"].mean(),
        "Repeated_Within_20_std_%": repeat_df["Within_20_%"].std()
    }

    return summary, repeat_df


# ============================================================
# 12. PREDICTION PLOT FUNCTION: 3 x 2, TEST ONLY
# ============================================================

def plot_prediction_panel(data, ax=None, panel_label=None, combined=False):

    colors = COLOR_SCHEMES[SCHEME_ID]

    c_test_face = colors["test_face"]
    c_test_edge = colors["test_edge"]
    c_test_hist = colors["test_hist"]
    c_test_curve = colors["test_curve"]
    c_band = colors["band"]

    model_name = data["model_name"]

    y_true = np.asarray(data["y_test_true"]).reshape(-1)
    y_pred = np.asarray(data["y_test_pred"]).reshape(-1)

    own_fig = False

    if ax is None:
        fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=150)
        own_fig = True
    else:
        fig = ax.figure

    # Test points only; doubled size
    ax.scatter(
        y_true,
        y_pred,
        color=c_test_face,
        edgecolors=c_test_edge,
        s=64 if combined else 88,
        linewidths=0.80 if combined else 0.95,
        alpha=0.90,
        label="Test",
        zorder=3
    )

    all_vals = np.concatenate([y_true, y_pred])
    val_min, val_max = np.min(all_vals), np.max(all_vals)
    val_margin = (val_max - val_min) * 0.10 if val_max > val_min else 1.0

    ax_min = max(0, val_min - val_margin)
    ax_max = val_max + val_margin

    line_x = np.linspace(ax_min, ax_max, 300)

    # 1:1 line
    ax.plot(
        line_x,
        line_x,
        "--",
        color="black",
        linewidth=1.8 if combined else 2.1,
        label="1:1 line",
        zorder=1
    )

    # ±20% lines
    ax.plot(
        line_x,
        1.2 * line_x,
        ":",
        color=c_band,
        linewidth=1.6 if combined else 1.9,
        label="±20%",
        zorder=1
    )

    ax.plot(
        line_x,
        0.8 * line_x,
        ":",
        color=c_band,
        linewidth=1.6 if combined else 1.9,
        zorder=1
    )

    ax.set_xlim(ax_min, ax_max)
    ax.set_ylim(ax_min, ax_max)

    # Doubled font size
    ax.set_xlabel("Measured strength (MPa)", fontsize=16 if combined else 24)
    ax.set_ylabel("Predicted strength (MPa)", fontsize=16 if combined else 24)

    if panel_label is not None:
        ax.text(
            0.03,
            0.98,
            panel_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=18 if combined else 22,
            fontweight="bold"
        )

    # All model names red
    ax.text(
        0.17 if combined else 0.12,
        0.98,
        DISPLAY_NAMES.get(model_name, model_name),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=17 if combined else 22,
        fontweight="bold",
        color=MODEL_TEXT_COLORS.get(model_name, "#E53E3E")
    )

    metrics = calculate_metrics(y_true, y_pred)

    metrics_text = (
        f"R² = {metrics['R2']:.3f}\n"
        f"Bias = {metrics['Bias']:.2f}\n"
        f"RMSE = {metrics['RMSE']:.2f}\n"
        f"MAE = {metrics['MAE']:.2f}\n"
        f"MAPE = {metrics['MAPE_%']:.2f}%\n"
        f"±20% = {metrics['Within_20_%']:.1f}%"
    )

    ax.text(
        0.965,
        0.045,
        metrics_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=12 if combined else 18,
        linespacing=1.15,
        bbox=dict(
            boxstyle="round,pad=0.22",
            facecolor="white",
            edgecolor="none",
            alpha=0.72
        )
    )

    # Error histogram: test error only
    err = y_pred - y_true

    err_min = np.min(err)
    err_max = np.max(err)

    err_margin = (err_max - err_min) * 0.15 if err_max > err_min else 1.0

    err_low = err_min - err_margin
    err_high = err_max + err_margin

    bins = np.linspace(err_low, err_high, 16)

    if combined:
        axins = inset_axes(
            ax,
            width="36%",
            height="23%",
            loc="upper left",
            bbox_to_anchor=(0.05, -0.10, 1, 1),
            bbox_transform=ax.transAxes,
            borderpad=0.45
        )
    else:
        axins = inset_axes(
            ax,
            width="36%",
            height="24%",
            loc="upper left",
            bbox_to_anchor=(0.06, -0.09, 1, 1),
            bbox_transform=ax.transAxes,
            borderpad=0.55
        )

    axins.hist(
        err,
        bins=bins,
        color=c_test_hist,
        edgecolor="black",
        linewidth=0.90 if combined else 1.10,
        alpha=0.88
    )

    x_grid = np.linspace(err_low, err_high, 250)
    bin_width = bins[1] - bins[0]

    if np.std(err) > 1e-10:
        curve = norm.pdf(
            x_grid,
            np.mean(err),
            np.std(err)
        ) * len(err) * bin_width

        axins.plot(
            x_grid,
            curve,
            color=c_test_curve,
            linewidth=1.8 if combined else 2.2
        )

    axins.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1.2 if combined else 1.5
    )

    axins.set_xlabel("Error", fontsize=10 if combined else 15, labelpad=1)
    axins.set_ylabel("")

    axins.tick_params(
        axis="both",
        labelsize=8 if combined else 13,
        length=3.0
    )

    for spine in axins.spines.values():
        spine.set_linewidth(1.1 if combined else 1.4)

    ax.tick_params(
        axis="both",
        labelsize=14 if combined else 20,
        width=1.4,
        length=5.5
    )

    for spine in ax.spines.values():
        spine.set_linewidth(1.3 if combined else 1.6)

    ax.grid(False)

    if own_fig:
        handles = [
            plt.Line2D(
                [0],
                [0],
                marker="o",
                markersize=11,
                linestyle="None",
                markerfacecolor=c_test_face,
                markeredgecolor=c_test_edge,
                label="Test"
            ),
            plt.Line2D(
                [0],
                [0],
                color="black",
                linestyle="--",
                linewidth=2.0,
                label="1:1 line"
            ),
            plt.Line2D(
                [0],
                [0],
                color=c_band,
                linestyle=":",
                linewidth=2.0,
                label="±20%"
            )
        ]

        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.13),
            ncol=3,
            frameon=False,
            fontsize=17
        )

        plt.tight_layout(rect=[0, 0, 1, 0.96])

        return fig

    return None


def save_prediction_plots(all_plot_data):

    # Individual plots
    for plot_data in all_plot_data:

        model_name = plot_data["model_name"]
        safe_name = model_name.replace(" ", "_")

        fig = plot_prediction_panel(
            plot_data,
            ax=None,
            panel_label=None,
            combined=False
        )

        fig.savefig(
            os.path.join(FIG_INDIVIDUAL_DIR, f"{safe_name}_test_only_prediction_plot.png"),
            dpi=600,
            bbox_inches="tight"
        )

        fig.savefig(
            os.path.join(FIG_INDIVIDUAL_DIR, f"{safe_name}_test_only_prediction_plot.tiff"),
            dpi=600,
            bbox_inches="tight"
        )

        fig.savefig(
            os.path.join(FIG_INDIVIDUAL_DIR, f"{safe_name}_test_only_prediction_plot.pdf"),
            bbox_inches="tight"
        )

        plt.close(fig)

    # Combined 3 x 2 plot
    fig, axes = plt.subplots(
        3,
        2,
        figsize=(15.2, 21.0),
        dpi=150
    )

    axes = axes.flatten()

    for i, ax in enumerate(axes):
        if i < len(all_plot_data):
            plot_prediction_panel(
                all_plot_data[i],
                ax=ax,
                panel_label=PANEL_LABELS[i],
                combined=True
            )
        else:
            ax.axis("off")

    colors = COLOR_SCHEMES[SCHEME_ID]

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            markersize=11,
            linestyle="None",
            markerfacecolor=colors["test_face"],
            markeredgecolor=colors["test_edge"],
            label="Test"
        ),
        plt.Line2D(
            [0],
            [0],
            color="black",
            linestyle="--",
            linewidth=2.0,
            label="1:1 line"
        ),
        plt.Line2D(
            [0],
            [0],
            color=colors["band"],
            linestyle=":",
            linewidth=2.0,
            label="±20%"
        )
    ]

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        frameon=False,
        fontsize=18
    )

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    combined_base = os.path.join(
        FIG_COMBINED_DIR,
        "Figure_Combined_Test_Only_Prediction_Plots_3x2"
    )

    fig.savefig(combined_base + ".png", dpi=600, bbox_inches="tight")
    fig.savefig(combined_base + ".tiff", dpi=600, bbox_inches="tight")
    fig.savefig(combined_base + ".pdf", bbox_inches="tight")

    plt.close(fig)

    print("Saved combined 3x2 prediction figure:", combined_base + ".png")


# ============================================================
# 13. SEPARATE BAR PLOTS FOR:
#     80:20 SPLIT, 5-FOLD CV, 30 REPEATED VALIDATION
# ============================================================


def _style_bar_axes(ax):
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for spine in ax.spines.values():
        spine.set_linewidth(1.15)

    ax.tick_params(axis="both", width=1.05, length=4.2)



def _annotate_bars(ax, bars, fmt, fontsize=10):
    for bar in bars:
        value = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=fontsize
        )



def _single_validation_bar_figure(
    models,
    metric_values,
    validation_title,
    output_base
):
    """
    Creates one publication-ready bar figure for a single validation strategy.

    metric_values format:
    {
        "R2":   [values in model order],
        "RMSE": [values in model order],
        "MAE":  [values in model order]
    }
    """

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18.5, 5.8),
        dpi=150
    )

    metrics = [
        ("R2", "R²", "{:.3f}"),
        ("RMSE", "RMSE (MPa)", "{:.2f}"),
        ("MAE", "MAE (MPa)", "{:.2f}")
    ]

    x = np.arange(len(models))
    model_colors = [BAR_COLORS.get(m, "#777777") for m in models]

    for ax, (metric_key, ylabel, fmt) in zip(axes, metrics):

        values = np.asarray(metric_values[metric_key], dtype=float)

        bars = ax.bar(
            x,
            values,
            color=model_colors,
            edgecolor="black",
            linewidth=0.85,
            width=0.72
        )

        _annotate_bars(ax, bars, fmt, fontsize=10)

        ax.set_xticks(x)
        ax.set_xticklabels(
            [DISPLAY_NAMES.get(m, m) for m in models],
            rotation=22,
            ha="right"
        )

        ax.set_ylabel(ylabel, fontsize=12)

        if metric_key == "R2":
            ymin = max(0.0, float(np.nanmin(values)) - 0.04)
            ymax = min(1.01, float(np.nanmax(values)) + 0.03)
            ax.set_ylim(ymin, ymax)
        else:
            ax.set_ylim(0, float(np.nanmax(values)) * 1.22)

        _style_bar_axes(ax)

    # fig.suptitle(
    #     validation_title,
    #     fontsize=14,
    #     fontweight="bold",
    #     y=1.02
    # )

    handles = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=BAR_COLORS.get(m, "#777777"),
            edgecolor="black",
            linewidth=0.8
        )
        for m in models
    ]

    fig.legend(
        handles,
        [DISPLAY_NAMES.get(m, m) for m in models],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=len(models),
        frameon=False,
        title="Model",
        fontsize=9,
        title_fontsize=10
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    fig.savefig(output_base + ".png", dpi=600, bbox_inches="tight")
    fig.savefig(output_base + ".tiff", dpi=600, bbox_inches="tight")
    fig.savefig(output_base + ".pdf", bbox_inches="tight")

    plt.close(fig)

    print("Saved:", output_base + ".png")



def save_separate_internal_validation_bar_plots(
    split_results_df,
    cv_summary_df,
    repeated_summary_df
):
    """
    Saves three separate publication-ready bar figures:
    1. 80:20 split validation
    2. 5-fold cross-validation
    3. 30 repeated random splits

    Each figure contains three panels: R², RMSE, and MAE.
    """

    if split_results_df.empty or cv_summary_df.empty or repeated_summary_df.empty:
        print("Skipping separate bar plots because one or more result tables are empty.")
        return

    models = [m for m in MODEL_ORDER if m in split_results_df["Model"].values]

    # --------------------------------------------------------
    # 80:20 split validation
    # --------------------------------------------------------
    metric_values_8020 = {
        "R2": [],
        "RMSE": [],
        "MAE": []
    }

    for model in models:
        row = split_results_df[split_results_df["Model"] == model].iloc[0]
        metric_values_8020["R2"].append(row["Test_R2"])
        metric_values_8020["RMSE"].append(row["Test_RMSE"])
        metric_values_8020["MAE"].append(row["Test_MAE"])

    _single_validation_bar_figure(
        models=models,
        metric_values=metric_values_8020,
        validation_title="80:20 split internal validation",
        output_base=os.path.join(
            FIG_BAR_DIR,
            "Figure_Bar_80_20_Split_R2_RMSE_MAE"
        )
    )

    # --------------------------------------------------------
    # 5-fold cross-validation
    # --------------------------------------------------------
    metric_values_cv = {
        "R2": [],
        "RMSE": [],
        "MAE": []
    }

    for model in models:
        row = cv_summary_df[cv_summary_df["Model"] == model].iloc[0]
        metric_values_cv["R2"].append(row["CV_R2_mean"])
        metric_values_cv["RMSE"].append(row["CV_RMSE_mean"])
        metric_values_cv["MAE"].append(row["CV_MAE_mean"])

    _single_validation_bar_figure(
        models=models,
        metric_values=metric_values_cv,
        validation_title="5-fold cross-validation",
        output_base=os.path.join(
            FIG_BAR_DIR,
            "Figure_Bar_5Fold_CV_R2_RMSE_MAE"
        )
    )

    # --------------------------------------------------------
    # 30 repeated random splits
    # --------------------------------------------------------
    metric_values_repeated = {
        "R2": [],
        "RMSE": [],
        "MAE": []
    }

    for model in models:
        row = repeated_summary_df[repeated_summary_df["Model"] == model].iloc[0]
        metric_values_repeated["R2"].append(row["Repeated_R2_mean"])
        metric_values_repeated["RMSE"].append(row["Repeated_RMSE_mean"])
        metric_values_repeated["MAE"].append(row["Repeated_MAE_mean"])

    _single_validation_bar_figure(
        models=models,
        metric_values=metric_values_repeated,
        validation_title="30 repeated random splits",
        output_base=os.path.join(
            FIG_BAR_DIR,
            "Figure_Bar_30_Repeated_Splits_R2_RMSE_MAE"
        )
    )


# ============================================================
# 14. RUN ALL MODELS
# ============================================================

available_model_names = []

for model_name in MODEL_ORDER:

    if model_name == "XGBoost" and not HAS_XGB:
        print("Skipping XGBoost because xgboost is not installed.")
        continue

    if model_name == "LightGBM" and not HAS_LGBM:
        print("Skipping LightGBM because lightgbm is not installed.")
        continue

    if model_name == "TabPFN" and not HAS_TABPFN:
        print("Skipping TabPFN because tabpfn is not installed.")
        continue

    if model_name == "TabICL" and not HAS_TABICL:
        print("Skipping TabICL because tabicl is not installed.")
        continue

    available_model_names.append(model_name)

print("\nModels to run:", available_model_names)

split_rows = []
split_prediction_rows = []
plot_data_rows = []

cv_summary_rows = []
cv_fold_rows = []

repeated_summary_rows = []
repeated_all_rows = []

for model_name in available_model_names:

    print("\n" + "=" * 120)
    print(f"RUNNING MODEL: {model_name}")
    print("=" * 120)

    if RUN_8020_SPLIT:
        split_result, split_pred_df, plot_data = run_8020_split(
            model_name=model_name,
            X=X,
            y=y
        )

        split_rows.append(split_result)
        split_prediction_rows.append(split_pred_df)
        plot_data_rows.append(plot_data)

    if RUN_5FOLD_CV:
        cv_summary, cv_fold_df = run_5fold_cv(
            model_name=model_name,
            X=X,
            y=y
        )

        cv_summary_rows.append(cv_summary)
        cv_fold_rows.append(cv_fold_df)

    if RUN_30_REPEATED_SPLITS:
        repeated_summary, repeated_df = run_30_repeated_splits(
            model_name=model_name,
            X=X,
            y=y
        )

        repeated_summary_rows.append(repeated_summary)
        repeated_all_rows.append(repeated_df)


# ============================================================
# 15. COMPILE TABLES
# ============================================================

if split_rows:
    split_results_df = pd.DataFrame(split_rows)
    split_predictions_df = pd.concat(
        split_prediction_rows,
        ignore_index=True
    )

    split_results_df = split_results_df.sort_values(
        by="Test_R2",
        ascending=False
    ).reset_index(drop=True)

else:
    split_results_df = pd.DataFrame()
    split_predictions_df = pd.DataFrame()

if cv_summary_rows:
    cv_summary_df = pd.DataFrame(cv_summary_rows)
    cv_foldwise_df = pd.concat(
        cv_fold_rows,
        ignore_index=True
    )

    cv_summary_df = cv_summary_df.sort_values(
        by="CV_R2_mean",
        ascending=False
    ).reset_index(drop=True)

else:
    cv_summary_df = pd.DataFrame()
    cv_foldwise_df = pd.DataFrame()

if repeated_summary_rows:
    repeated_summary_df = pd.DataFrame(repeated_summary_rows)
    repeated_all_df = pd.concat(
        repeated_all_rows,
        ignore_index=True
    )

    repeated_summary_df = repeated_summary_df.sort_values(
        by="Repeated_R2_mean",
        ascending=False
    ).reset_index(drop=True)

else:
    repeated_summary_df = pd.DataFrame()
    repeated_all_df = pd.DataFrame()


# ============================================================
# 16. INTEGRATED SUMMARY
# ============================================================

integrated = pd.DataFrame({"Model": available_model_names})

if not split_results_df.empty:
    integrated = integrated.merge(
        split_results_df[[
            "Model",
            "Test_R2",
            "Test_RMSE",
            "Test_MAE",
            "Test_MAPE_%",
            "Test_Within_20_%",
            "R2_Gap",
            "RMSE_Gap"
        ]],
        on="Model",
        how="left"
    )

if not cv_summary_df.empty:
    integrated = integrated.merge(
        cv_summary_df[[
            "Model",
            "CV_R2_mean",
            "CV_R2_std",
            "CV_RMSE_mean",
            "CV_RMSE_std",
            "CV_MAE_mean",
            "CV_MAE_std"
        ]],
        on="Model",
        how="left"
    )

if not repeated_summary_df.empty:
    integrated = integrated.merge(
        repeated_summary_df[[
            "Model",
            "Repeated_R2_mean",
            "Repeated_R2_std",
            "Repeated_RMSE_mean",
            "Repeated_RMSE_std",
            "Repeated_MAE_mean",
            "Repeated_MAE_std"
        ]],
        on="Model",
        how="left"
    )

if "Test_R2" in integrated.columns:
    integrated["Rank_8020_Test_R2"] = integrated["Test_R2"].rank(
        ascending=False,
        method="min"
    )

if "CV_R2_mean" in integrated.columns:
    integrated["Rank_5Fold_CV_R2"] = integrated["CV_R2_mean"].rank(
        ascending=False,
        method="min"
    )

if "Repeated_R2_mean" in integrated.columns:
    integrated["Rank_30Repeated_R2"] = integrated["Repeated_R2_mean"].rank(
        ascending=False,
        method="min"
    )

rank_cols = [
    col for col in [
        "Rank_8020_Test_R2",
        "Rank_5Fold_CV_R2",
        "Rank_30Repeated_R2"
    ]
    if col in integrated.columns
]

if rank_cols:
    integrated["Average_Rank"] = integrated[rank_cols].mean(axis=1)

    integrated = integrated.sort_values(
        by=["Average_Rank", "Repeated_RMSE_mean"],
        ascending=[True, True]
    ).reset_index(drop=True)


# ============================================================
# 17. SAVE TABLES
# ============================================================

split_results_df.to_csv(
    os.path.join(TABLE_DIR, "Table_2A_Internal_8020_Split_Results_Selected_Models.csv"),
    index=False
)

split_predictions_df.to_csv(
    os.path.join(PRED_DIR, "Internal_8020_Train_Test_Predictions_Selected_Models_LongFormat.csv"),
    index=False
)

cv_summary_df.to_csv(
    os.path.join(TABLE_DIR, "Table_2B_5Fold_CV_Summary_Selected_Models.csv"),
    index=False
)

cv_foldwise_df.to_csv(
    os.path.join(TABLE_DIR, "Table_2B1_5Fold_CV_Foldwise_Results_Selected_Models.csv"),
    index=False
)

repeated_summary_df.to_csv(
    os.path.join(TABLE_DIR, "Table_2C_30Repeated_Split_Stability_Summary_Selected_Models.csv"),
    index=False
)

repeated_all_df.to_csv(
    os.path.join(TABLE_DIR, "Table_2C1_30Repeated_All_Runs_Selected_Models.csv"),
    index=False
)

integrated.to_csv(
    os.path.join(TABLE_DIR, "Table_2D_Integrated_Model_Selection_Summary_Selected_Models.csv"),
    index=False
)


# ============================================================
# 18. SAVE FIGURES
# ============================================================

if plot_data_rows:
    save_prediction_plots(plot_data_rows)

save_separate_internal_validation_bar_plots(
    split_results_df=split_results_df,
    cv_summary_df=cv_summary_df,
    repeated_summary_df=repeated_summary_df
)


# ============================================================
# 19. PRINT RESULTS
# ============================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 260)

print("\n\n" + "=" * 120)
print("TABLE 2A: INTERNAL 80:20 SPLIT RESULTS")
print("=" * 120)
print(split_results_df.round(4))

print("\n\n" + "=" * 120)
print("TABLE 2B: 5-FOLD CV SUMMARY")
print("=" * 120)
print(cv_summary_df.round(4))

print("\n\n" + "=" * 120)
print("TABLE 2C: 30 REPEATED SPLIT STABILITY SUMMARY")
print("=" * 120)
print(repeated_summary_df.round(4))

print("\n\n" + "=" * 120)
print("TABLE 2D: INTEGRATED MODEL SELECTION SUMMARY")
print("=" * 120)
print(integrated.round(4))


# ============================================================
# 20. BEST MODEL SUMMARY
# ============================================================

print("\n" + "=" * 120)
print("BEST MODEL SUMMARY")
print("=" * 120)

if not split_results_df.empty:
    best_split = split_results_df.iloc[0]

    print(
        f"Best by 80:20 test R2: {best_split['Model']} | "
        f"R2={best_split['Test_R2']:.4f}, "
        f"RMSE={best_split['Test_RMSE']:.4f}, "
        f"MAE={best_split['Test_MAE']:.4f}"
    )

if not cv_summary_df.empty:
    best_cv = cv_summary_df.iloc[0]

    print(
        f"Best by 5-fold CV mean R2: {best_cv['Model']} | "
        f"R2={best_cv['CV_R2_mean']:.4f}, "
        f"RMSE={best_cv['CV_RMSE_mean']:.4f}, "
        f"MAE={best_cv['CV_MAE_mean']:.4f}"
    )

if not repeated_summary_df.empty:
    best_repeat = repeated_summary_df.iloc[0]

    print(
        f"Best by 30 repeated split mean R2: {best_repeat['Model']} | "
        f"R2={best_repeat['Repeated_R2_mean']:.4f}, "
        f"RMSE={best_repeat['Repeated_RMSE_mean']:.4f}, "
        f"MAE={best_repeat['Repeated_MAE_mean']:.4f}"
    )

if not integrated.empty:
    best_integrated = integrated.iloc[0]

    print(
        f"Overall best by average rank: {best_integrated['Model']} | "
        f"Average rank={best_integrated['Average_Rank']:.2f}"
    )

print("\n" + "=" * 120)
print("PAPER STEP 2 SELECTED MODEL COMPARISON COMPLETED")
print("=" * 120)
print("Results and figures saved in:", OUTPUT_DIR)