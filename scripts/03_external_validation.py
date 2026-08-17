# ============================================================
# PAPER STEP 3:
# EXTERNAL VALIDATION PLOTS IN SAME STYLE AS INTERNAL PLOTS
#
# Models:
# TabPFN and TabICL only
#
# Main outputs:
# 1. External prediction plot, same style as internal prediction plot:
#    fig_08_external_prediction_tabpfn_tabicl.png
#
# 2. External metric bar plot:
#    fig_09_external_metric_comparison.png
#
# Output folder:
# results/03_external_validation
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

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:
    torch = None
    DEVICE = "cpu"

print("Using device:", DEVICE)


# ============================================================
# 2. CONFIGURATION
# ============================================================

BASE_SEARCH_DIR = "."

OUTPUT_DIR = "results/03_external_validation"

TABLE_DIR_OUT = os.path.join(OUTPUT_DIR, "Tables")
FIGURE_DIR_OUT = os.path.join(OUTPUT_DIR, "Figures")
PRED_DIR_OUT = os.path.join(OUTPUT_DIR, "Predictions")

for folder in [OUTPUT_DIR, TABLE_DIR_OUT, FIGURE_DIR_OUT, PRED_DIR_OUT]:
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

MODEL_ORDER = ["TabPFN", "TabICL"]
PANEL_LABELS = ["(a)", "(b)"]

DISPLAY_NAMES = {
    "TabPFN": "TabPFN",
    "TabICL": "TabICL"
}

# Same red model name style as internal plot
MODEL_TEXT_COLORS = {
    "TabPFN": "#E53E3E",
    "TabICL": "#E53E3E"
}

# Same scatter/error histogram color scheme as internal plot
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

# Bar colors for external metric comparison
BAR_COLORS = {
    "TabPFN": "#E76F51",
    "TabICL": "#2B62B9"
}

RANDOM_STATE = 42
BAND20 = 20

# Set True if you want to retrain and overwrite previous external predictions
FORCE_REGENERATE_PREDICTIONS = True


# ============================================================
# 3. MATPLOTLIB STYLE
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
# 4. FILE SEARCH HELPERS
# ============================================================

def find_file(filename, search_dir="."):
    matches = []

    for root, _, files in os.walk(search_dir):
        if filename in files:
            matches.append(os.path.join(root, filename))

    if not matches:
        return None

    preferred_keywords = [
        "results/03_external_validation",
        "PAPER_STEP_1_DATA_DESCRIPTION_RESULTS",
        "Clean_Datasets",
        "Tables",
        "Predictions"
    ]

    for keyword in preferred_keywords:
        preferred = [p for p in matches if keyword in p]
        if preferred:
            return preferred[0]

    return matches[0]


def find_first_existing(possible_names, search_dir="."):
    for name in possible_names:
        path = find_file(name, search_dir)
        if path is not None:
            return path
    return None


def print_found(label, path):
    if path is None:
        print(f"{label}: NOT FOUND")
    else:
        print(f"{label}: {path}")


# ============================================================
# 5. METRICS
# ============================================================

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def corr_r(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return np.nan

    return float(np.corrcoef(y_true, y_pred)[0, 1])


def mape(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    denom = np.maximum(np.abs(y_true), 1e-8)

    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)


def bias(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    return float(np.mean(y_pred - y_true))


def within_percent(y_true, y_pred, percent=20):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    denom = np.maximum(np.abs(y_true), 1e-8)
    ape = np.abs((y_true - y_pred) / denom) * 100

    return float(np.mean(ape <= percent) * 100)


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
# 6. MODEL BUILDERS FOR TABPFN AND TABICL
# ============================================================

def build_tabpfn(random_state=42):
    try:
        from tabpfn import TabPFNRegressor
    except ImportError:
        raise ImportError("tabpfn is not installed. Install using: pip install tabpfn")

    try:
        return TabPFNRegressor(device=DEVICE, random_state=random_state)
    except TypeError:
        try:
            return TabPFNRegressor(device=DEVICE)
        except TypeError:
            return TabPFNRegressor()


def build_tabicl(random_state=42):
    try:
        from tabicl import TabICLRegressor
    except ImportError:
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


def fit_model(model_name, X_train_df, y_train, random_state=42):
    imputer, scaler, X_train_scaled = fit_preprocess(X_train_df)

    if model_name == "TabPFN":
        model = build_tabpfn(random_state=random_state)
    elif model_name == "TabICL":
        model = build_tabicl(random_state=random_state)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    model.fit(
        np.asarray(X_train_scaled, dtype=np.float32),
        np.asarray(y_train).reshape(-1)
    )

    return {
        "model_name": model_name,
        "model": model,
        "imputer": imputer,
        "scaler": scaler
    }


def predict_model(fitted, X_df):
    X_scaled = apply_preprocess(
        X_df=X_df,
        imputer=fitted["imputer"],
        scaler=fitted["scaler"]
    )

    y_pred = fitted["model"].predict(np.asarray(X_scaled, dtype=np.float32))

    return np.asarray(y_pred, dtype=float).reshape(-1)


# ============================================================
# 7. FIND OR GENERATE EXTERNAL PREDICTIONS
# ============================================================

print("\n" + "=" * 100)
print("SEARCHING EXTERNAL FILES")
print("=" * 100)

external_results_path = find_first_existing(
    [
        "Table_3A_External_D2_Validation_Results_TabPFN_TabICL_Only.csv",
        "Table_3A_External_D2_Validation_Results.csv"
    ],
    BASE_SEARCH_DIR
)

external_pred_path = find_first_existing(
    [
        "External_D2_Predictions_TabPFN_TabICL_Only.csv",
        "External_D2_Predictions_All_Models.csv",
        "External_D2_and_D1_Training_Predictions_All_Models.csv"
    ],
    BASE_SEARCH_DIR
)

print_found("External results table", external_results_path)
print_found("External prediction file", external_pred_path)


def generate_predictions_if_needed():
    global external_results_path, external_pred_path

    if external_pred_path is not None and not FORCE_REGENERATE_PREDICTIONS:
        print("\nExisting external prediction file found. Reusing it.")
        return

    print("\n" + "=" * 100)
    print("EXTERNAL PREDICTION FILE NOT FOUND OR FORCE_REGENERATE_PREDICTIONS=True")
    print("TRAINING TabPFN AND TabICL ON D1 AND PREDICTING D2")
    print("=" * 100)

    d1_path = find_file("D1_clean_for_modeling.csv", BASE_SEARCH_DIR)
    d2_path = find_file("D2_external_clean_nonoverlapping.csv", BASE_SEARCH_DIR)

    if d1_path is None or d2_path is None:
        raise FileNotFoundError(
            "Could not find required clean datasets:\n"
            "D1_clean_for_modeling.csv\n"
            "D2_external_clean_nonoverlapping.csv"
        )

    print("Found model-development dataset:", d1_path)
    print("Found external validation dataset:", d2_path)

    D1 = pd.read_csv(d1_path)
    D2 = pd.read_csv(d2_path)

    D1.columns = D1.columns.str.strip()
    D2.columns = D2.columns.str.strip()

    D1 = D1[ALL_COLUMNS].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    D2 = D2[ALL_COLUMNS].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    X_D1 = D1[FEATURES].copy()
    y_D1 = D1[TARGET].astype(float).copy()

    X_D2 = D2[FEATURES].copy()
    y_D2 = D2[TARGET].astype(float).copy()

    external_rows = []
    prediction_dfs = []

    for model_name in MODEL_ORDER:
        print("\n" + "-" * 100)
        print(f"TRAINING AND EXTERNAL VALIDATION: {model_name}")
        print("-" * 100)

        fitted = fit_model(
            model_name=model_name,
            X_train_df=X_D1,
            y_train=y_D1,
            random_state=RANDOM_STATE
        )

        y_D2_pred = predict_model(fitted, X_D2)
        metrics = calculate_metrics(y_D2, y_D2_pred)

        external_rows.append({
            "Model": model_name,
            "Dataset": "Non-overlapping external validation dataset",
            "R": metrics["R"],
            "R2": metrics["R2"],
            "Bias": metrics["Bias"],
            "RMSE": metrics["RMSE"],
            "MAE": metrics["MAE"],
            "MAPE_%": metrics["MAPE_%"],
            "Within_20_%": metrics["Within_20_%"]
        })

        pred_external_df = pd.DataFrame({
            "Model": model_name,
            "Dataset": "Non-overlapping external validation dataset",
            "Actual": y_D2.values,
            "Predicted": y_D2_pred,
            "Residual": y_D2.values - y_D2_pred,
            "Absolute_Error": np.abs(y_D2.values - y_D2_pred),
            "Absolute_Percentage_Error_%": (
                np.abs((y_D2.values - y_D2_pred) / np.maximum(np.abs(y_D2.values), 1e-8)) * 100
            )
        })

        prediction_dfs.append(pred_external_df)

        print(pd.DataFrame([external_rows[-1]]).round(4))

    external_results_df = pd.DataFrame(external_rows)
    all_predictions_df = pd.concat(prediction_dfs, ignore_index=True)

    external_results_path = os.path.join(
        TABLE_DIR_OUT,
        "Table_3A_External_D2_Validation_Results_TabPFN_TabICL_Only.csv"
    )

    external_pred_path = os.path.join(
        PRED_DIR_OUT,
        "External_D2_Predictions_TabPFN_TabICL_Only.csv"
    )

    external_results_df.to_csv(external_results_path, index=False)
    all_predictions_df.to_csv(external_pred_path, index=False)

    print("\nGenerated:")
    print(external_results_path)
    print(external_pred_path)


generate_predictions_if_needed()


# ============================================================
# 8. LOAD EXTERNAL RESULTS AND PREDICTIONS
# ============================================================

external_results_df = pd.read_csv(external_results_path)
pred_df = pd.read_csv(external_pred_path)

external_results_df.columns = external_results_df.columns.str.strip()
pred_df.columns = pred_df.columns.str.strip()


def detect_actual_pred_columns(df):
    cols = list(df.columns)

    actual_candidates = ["Actual", "Measured", "Measured_Strength", "True", "y_true", "Strength"]
    pred_candidates = ["Predicted", "Prediction", "Predicted_Strength", "y_pred"]
    model_candidates = ["Model", "model"]

    actual_col = next((c for c in actual_candidates if c in cols), None)
    pred_col = next((c for c in pred_candidates if c in cols), None)
    model_col = next((c for c in model_candidates if c in cols), None)

    if actual_col is None or pred_col is None:
        raise ValueError(f"Could not detect actual/predicted columns. Available columns: {cols}")

    if model_col is None:
        raise ValueError("Prediction CSV must contain a Model column.")

    return model_col, actual_col, pred_col


model_col, actual_col, pred_col = detect_actual_pred_columns(pred_df)

# Keep only external rows and only TabPFN/TabICL
if "Dataset" in pred_df.columns:
    external_mask = pred_df["Dataset"].astype(str).str.lower().str.contains("external|d2|no-overlap")
    if external_mask.any():
        pred_df = pred_df[external_mask].copy()

pred_df = pred_df[pred_df[model_col].isin(MODEL_ORDER)].copy().reset_index(drop=True)
external_results_df = external_results_df[external_results_df["Model"].isin(MODEL_ORDER)].copy().reset_index(drop=True)

# Save filtered external-only files
external_results_df.to_csv(
    os.path.join(TABLE_DIR_OUT, "Table_3A_External_D2_Validation_Results_TabPFN_TabICL_Only.csv"),
    index=False
)

pred_df.to_csv(
    os.path.join(PRED_DIR_OUT, "External_D2_Predictions_TabPFN_TabICL_Only.csv"),
    index=False
)


# ============================================================
# 9. INTERNAL-STYLE EXTERNAL PREDICTION PLOT FUNCTION
# ============================================================

def plot_external_prediction_panel(data, ax=None, panel_label=None, combined=True):

    colors = COLOR_SCHEMES[SCHEME_ID]

    c_test_face = colors["test_face"]
    c_test_edge = colors["test_edge"]
    c_test_hist = colors["test_hist"]
    c_test_curve = colors["test_curve"]
    c_band = colors["band"]

    model_name = data["model_name"]

    y_true = np.asarray(data["y_true"]).reshape(-1)
    y_pred = np.asarray(data["y_pred"]).reshape(-1)

    if ax is None:
        fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=150)
        own_fig = True
    else:
        fig = ax.figure
        own_fig = False

    # External test points: same style as internal plot
    ax.scatter(
        y_true,
        y_pred,
        color=c_test_face,
        edgecolors=c_test_edge,
        s=64 if combined else 88,
        linewidths=0.80 if combined else 0.95,
        alpha=0.90,
        label="External test",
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

    # Model name: same red style as internal plot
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

    # Inset error histogram: same as internal plot
    err = y_pred - y_true

    err_min = np.min(err)
    err_max = np.max(err)
    err_margin = (err_max - err_min) * 0.15 if err_max > err_min else 1.0

    err_low = err_min - err_margin
    err_high = err_max + err_margin

    bins = np.linspace(err_low, err_high, 16)

    axins = inset_axes(
        ax,
        width="36%",
        height="23%",
        loc="upper left",
        bbox_to_anchor=(0.05, -0.10, 1, 1),
        bbox_transform=ax.transAxes,
        borderpad=0.45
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
        return fig

    return None


# ============================================================
# 10. SAVE INTERNAL-STYLE EXTERNAL PREDICTION PLOTS
# ============================================================

external_plot_data = []

for model_name in MODEL_ORDER:
    temp = pred_df[pred_df[model_col] == model_name].copy().reset_index(drop=True)

    y_true = temp[actual_col].astype(float).values
    y_pred = temp[pred_col].astype(float).values

    external_plot_data.append({
        "model_name": model_name,
        "y_true": y_true,
        "y_pred": y_pred
    })

    # Individual plot
    fig = plot_external_prediction_panel(
        external_plot_data[-1],
        ax=None,
        panel_label=None,
        combined=False
    )

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            markersize=11,
            linestyle="None",
            markerfacecolor=COLOR_SCHEMES[SCHEME_ID]["test_face"],
            markeredgecolor=COLOR_SCHEMES[SCHEME_ID]["test_edge"],
            label="External test"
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
            color=COLOR_SCHEMES[SCHEME_ID]["band"],
            linestyle=":",
            linewidth=2.0,
            label="±20%"
        )
    ]

    fig.axes[0].legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=3,
        frameon=False,
        fontsize=17
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    safe_name = model_name.replace(" ", "_")

    fig.savefig(
        os.path.join(FIGURE_DIR_OUT, f"{safe_name}_external_prediction_plot.png"),
        dpi=600,
        bbox_inches="tight"
    )

    fig.savefig(
        os.path.join(FIGURE_DIR_OUT, f"{safe_name}_external_prediction_plot.tiff"),
        dpi=600,
        bbox_inches="tight"
    )

    fig.savefig(
        os.path.join(FIGURE_DIR_OUT, f"{safe_name}_external_prediction_plot.pdf"),
        bbox_inches="tight"
    )

    plt.close(fig)


# Combined 1 x 2 external plot
fig, axes = plt.subplots(
    1,
    2,
    figsize=(15.2, 7.2),
    dpi=150
)

axes = axes.flatten()

for i, ax in enumerate(axes):
    plot_external_prediction_panel(
        external_plot_data[i],
        ax=ax,
        panel_label=PANEL_LABELS[i],
        combined=True
    )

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
        label="External test"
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
    bbox_to_anchor=(0.5, 1.03),
    ncol=3,
    frameon=False,
    fontsize=18
)

plt.tight_layout(rect=[0, 0, 1, 0.94])

external_prediction_base = os.path.join(
    FIGURE_DIR_OUT,
    "fig_08_external_prediction_tabpfn_tabicl"
)

fig.savefig(external_prediction_base + ".png", dpi=600, bbox_inches="tight")
fig.savefig(external_prediction_base + ".tiff", dpi=600, bbox_inches="tight")
fig.savefig(external_prediction_base + ".pdf", bbox_inches="tight")

# Also save using your older filename, so old LaTeX links can still work
old_external_prediction_base = os.path.join(
    FIGURE_DIR_OUT,
    "Figure_3B1_External_D2_Predicted_vs_Measured_TabPFN_TabICL_Only_No_Title"
)

fig.savefig(old_external_prediction_base + ".png", dpi=600, bbox_inches="tight")
fig.savefig(old_external_prediction_base + ".tiff", dpi=600, bbox_inches="tight")
fig.savefig(old_external_prediction_base + ".pdf", bbox_inches="tight")

plt.close(fig)

print("Saved external prediction plot:")
print(external_prediction_base + ".png")


# ============================================================
# 11. EXTERNAL METRIC BAR PLOT
#     Same purpose as previous external bar plot
# ============================================================

external_metric_rows = []

for model_name in MODEL_ORDER:
    temp = pred_df[pred_df[model_col] == model_name].copy().reset_index(drop=True)

    y_true = temp[actual_col].astype(float).values
    y_pred = temp[pred_col].astype(float).values

    metrics = calculate_metrics(y_true, y_pred)

    external_metric_rows.append({
        "Model": model_name,
        "R": metrics["R"],
        "R2": metrics["R2"],
        "RMSE": metrics["RMSE"],
        "MAE": metrics["MAE"],
        "MAPE_%": metrics["MAPE_%"],
        "Within_20_%": metrics["Within_20_%"]
    })

external_metric_df = pd.DataFrame(external_metric_rows)

external_metric_df.to_csv(
    os.path.join(TABLE_DIR_OUT, "Table_External_Direct_Metrics_TabPFN_TabICL.csv"),
    index=False
)

fig, axes = plt.subplots(
    1,
    3,
    figsize=(12.8, 4.9),
    dpi=150
)

metrics_to_plot = [
    ("R2", "R²", "{:.3f}"),
    ("RMSE", "RMSE (MPa)", "{:.2f}"),
    ("MAE", "MAE (MPa)", "{:.2f}")
]

x = np.arange(len(MODEL_ORDER))
bar_colors = [BAR_COLORS[m] for m in MODEL_ORDER]

for ax, (metric_key, ylabel, fmt) in zip(axes, metrics_to_plot):

    values = external_metric_df.set_index("Model").loc[MODEL_ORDER, metric_key].values.astype(float)

    bars = ax.bar(
        x,
        values,
        color=bar_colors,
        edgecolor="black",
        linewidth=0.85,
        width=0.62
    )

    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER, fontsize=11)

    ax.set_ylabel(ylabel, fontsize=12)

    if metric_key == "R2":
        ax.set_ylim(0.90, 1.00)
    else:
        ax.set_ylim(0, np.nanmax(values) * 1.25)

    for bar in bars:
        value = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=10
        )

    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for spine in ax.spines.values():
        spine.set_linewidth(1.15)

    ax.tick_params(axis="both", width=1.05, length=4.2)

plt.tight_layout()

external_metric_base = os.path.join(
    FIGURE_DIR_OUT,
    "fig_09_external_metric_comparison"
)

fig.savefig(external_metric_base + ".png", dpi=600, bbox_inches="tight")
fig.savefig(external_metric_base + ".tiff", dpi=600, bbox_inches="tight")
fig.savefig(external_metric_base + ".pdf", bbox_inches="tight")

# Also save using your older filename
old_external_metric_base = os.path.join(
    FIGURE_DIR_OUT,
    "Figure_3B2_External_D2_R2_RMSE_MAE_TabPFN_TabICL_Only_No_Title"
)

fig.savefig(old_external_metric_base + ".png", dpi=600, bbox_inches="tight")
fig.savefig(old_external_metric_base + ".tiff", dpi=600, bbox_inches="tight")
fig.savefig(old_external_metric_base + ".pdf", bbox_inches="tight")

plt.close(fig)

print("Saved external metric bar plot:")
print(external_metric_base + ".png")


# ============================================================
# 12. SUMMARY
# ============================================================

plot_summary = pd.DataFrame([
    {
        "Figure": "fig_08_external_prediction_tabpfn_tabicl",
        "Use": "Main manuscript",
        "Purpose": "External measured-vs-predicted comparison for TabPFN and TabICL in the same style as internal prediction plots."
    },
    {
        "Figure": "fig_09_external_metric_comparison",
        "Use": "Main manuscript",
        "Purpose": "External validation R2, RMSE, and MAE comparison for TabPFN and TabICL."
    }
])

plot_summary.to_csv(
    os.path.join(TABLE_DIR_OUT, "Table_External_Validation_Plotting_Summary.csv"),
    index=False
)

print("\n" + "=" * 100)
print("EXTERNAL VALIDATION PLOTTING COMPLETED")
print("=" * 100)
print("Models included:", MODEL_ORDER)
print("Main external prediction plot:", external_prediction_base + ".png")
print("Main external metric plot:", external_metric_base + ".png")