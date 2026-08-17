# ============================================================
# FINAL TABPFN EXPLAINABILITY CODE
# Kernel SHAP on the WHOLE no-overlap external validation dataset
# + same plotting style as previous Kernel-SHAP code
# ============================================================

import os
import time
import warnings
warnings.filterwarnings("ignore")

# If TabPFN needs a license token in your environment, uncomment this line.
# os.environ["TABPFN_TOKEN"] = "PASTE_YOUR_TOKEN_HERE"
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "true")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import shap

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance
from tabpfn import TabPFNRegressor

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_SEARCH_DIR = "."
OUTPUT_DIR = "results/04_explainability"
FIGURE_DIR = os.path.join(OUTPUT_DIR, "Figures")
TABLE_DIR = os.path.join(OUTPUT_DIR, "Tables")
PRED_DIR = os.path.join(OUTPUT_DIR, "Predictions")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "Checkpoints")
for d in [OUTPUT_DIR, FIGURE_DIR, TABLE_DIR, PRED_DIR, CHECKPOINT_DIR]:
    os.makedirs(d, exist_ok=True)

TARGET = "Strength"
FEATURES = [
    "Cement", "BFS", "Fly ash", "Water", "Superplasticizer",
    "Coarse aggregate", "Fine aggregate", "Age"
]
ALL_COLUMNS = FEATURES + [TARGET]

DISPLAY_LABELS = {
    "Cement": "Cement",
    "BFS": "BFS",
    "Fly ash": "Fly ash",
    "Water": "Water",
    "Superplasticizer": "SP",
    "Coarse aggregate": "Coarse agg.",
    "Fine aggregate": "Fine agg.",
    "Age": "Age"
}

DISPLAY_LABELS_UNITS = {
    "Cement": "Cement (kg/m³)",
    "BFS": "BFS (kg/m³)",
    "Fly ash": "Fly ash (kg/m³)",
    "Water": "Water (kg/m³)",
    "Superplasticizer": "SP (kg/m³)",
    "Coarse aggregate": "Coarse agg. (kg/m³)",
    "Fine aggregate": "Fine agg. (kg/m³)",
    "Age": "Age (days)"
}

RANDOM_STATE = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --------------------------
# SHAP settings
# --------------------------
# Full external dataset will be explained. Do not change for final manuscript.
EXPLAIN_FULL_EXTERNAL_DATASET = True

# Background sample from the model-development dataset.
# 30–80 is usually practical; 50 is a good balance.
BACKGROUND_SAMPLE_SIZE = 50

# Kernel SHAP approximation budget. Increase to 500 if time allows.
KERNEL_SHAP_NSAMPLES = 200

# SHAP is calculated in batches and checkpointed.
SHAP_BATCH_SIZE = 25

# --------------------------
# Supporting interpretation settings
# --------------------------
TOP_FEATURES_FOR_PDP = 4
PDP_GRID_POINTS = 35
ICE_SAMPLES = 50

RUN_PERMUTATION_IMPORTANCE = True
PERMUTATION_REPEATS = 20

RUN_LOCO_ALE = False
TOP_FEATURES_FOR_ALE = 4
ALE_BINS = 8

RUN_SHAP_DEPENDENCE_PLOTS = False
TOP_FEATURES_FOR_DEPENDENCE = 6

# --------------------------
# Figure style
# --------------------------
SHAP_BAR_COLOR = "#006D77"
SUMMARY_CMAP = "magma"
ICE_COLOR = "#B7B7A4"
PDP_COLOR = "#7A1E48"
PERM_COLOR = "#CA6702"
ZERO_LINE_COLOR = "#222222"
DEPENDENCE_CMAP = "cividis"
LOCO_COLORS = ["#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51", "#8AB17D", "#6D6875", "#BC6C25"]
ALE_COLORS = ["#006D77", "#7A1E48", "#CA6702", "#5F0F40"]

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "axes.linewidth": 1.15,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})

print("Using device:", DEVICE)
print("Output directory:", OUTPUT_DIR)

# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def find_file(filename, search_dir="."):
    matches = []
    for root, _, files in os.walk(search_dir):
        if filename in files:
            matches.append(os.path.join(root, filename))
    if not matches:
        return None
    preferred = [p for p in matches if "PAPER_STEP_1_DATA_DESCRIPTION_RESULTS" in p or "Clean_Datasets" in p]
    return preferred[0] if preferred else matches[0]


def save_figure(fig, filename_base):
    png_path = os.path.join(FIGURE_DIR, f"{filename_base}.png")
    tiff_path = os.path.join(FIGURE_DIR, f"{filename_base}.tiff")
    pdf_path = os.path.join(FIGURE_DIR, f"{filename_base}.pdf")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(tiff_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print("Saved:", png_path)
    print("Saved:", tiff_path)
    print("Saved:", pdf_path)


def style_axis(ax):
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.15)
    ax.spines["bottom"].set_linewidth(1.15)
    ax.tick_params(axis="both", width=1.0, length=4)


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    eps = 1e-8
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), eps))) * 100)


def within_percent(y_true, y_pred, percent=15):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    eps = 1e-8
    ape = np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), eps)) * 100
    return float(np.mean(ape <= percent) * 100)


def calculate_metrics(y_true, y_pred):
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": rmse(y_true, y_pred),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MAPE_%": mape(y_true, y_pred),
        "Within_15%": within_percent(y_true, y_pred, 15),
        "Within_20%": within_percent(y_true, y_pred, 20),
    }


def build_tabpfn(random_state=42):
    try:
        return TabPFNRegressor(device=DEVICE, random_state=random_state)
    except TypeError:
        try:
            return TabPFNRegressor(device=DEVICE)
        except TypeError:
            return TabPFNRegressor()


def stratified_background_by_target(y, n_samples, n_bins=12, random_state=42):
    rng = np.random.default_rng(random_state)
    y_series = pd.Series(np.asarray(y).reshape(-1)).reset_index(drop=True)
    if n_samples >= len(y_series):
        return np.arange(len(y_series), dtype=int)
    bins = pd.qcut(y_series, q=min(n_bins, y_series.nunique()), duplicates="drop")
    selected = []
    per_bin = max(1, int(np.ceil(n_samples / bins.nunique())))
    for _, idx in y_series.groupby(bins, observed=False).groups.items():
        idx = np.asarray(list(idx), dtype=int)
        selected.extend(rng.choice(idx, size=min(per_bin, len(idx)), replace=False).tolist())
    selected = np.asarray(selected, dtype=int)
    if len(selected) > n_samples:
        selected = rng.choice(selected, size=n_samples, replace=False)
    if len(selected) < n_samples:
        remaining = np.setdiff1d(np.arange(len(y_series)), selected)
        needed = n_samples - len(selected)
        if len(remaining) > 0:
            selected = np.concatenate([selected, rng.choice(remaining, size=min(needed, len(remaining)), replace=False)])
    return np.asarray(selected, dtype=int)

# ============================================================
# 3. LOAD CLEAN DATASETS
# ============================================================

D1_PATH = find_file("D1_clean_for_modeling.csv", BASE_SEARCH_DIR)
D2_PATH = find_file("D2_external_clean_nonoverlapping.csv", BASE_SEARCH_DIR)
if D1_PATH is None:
    raise FileNotFoundError("D1_clean_for_modeling.csv not found.")
if D2_PATH is None:
    raise FileNotFoundError("D2_external_clean_nonoverlapping.csv not found.")

print("\nModel-development dataset:", D1_PATH)
print("No-overlap external validation dataset:", D2_PATH)

D1 = pd.read_csv(D1_PATH)
D2 = pd.read_csv(D2_PATH)
D1.columns = D1.columns.str.strip()
D2.columns = D2.columns.str.strip()
D1 = D1[ALL_COLUMNS].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
D2 = D2[ALL_COLUMNS].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

X_D1 = D1[FEATURES].copy()
y_D1 = D1[TARGET].astype(float).copy()
X_D2 = D2[FEATURES].copy()
y_D2 = D2[TARGET].astype(float).copy()

print("\nLoaded datasets")
print("Model-development dataset:", D1.shape)
print("No-overlap external validation dataset:", D2.shape)

# ============================================================
# 4. PREPROCESSING + FINAL MODEL
# ============================================================

imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()
X_D1_imp = imputer.fit_transform(X_D1)
X_D1_scaled = scaler.fit_transform(X_D1_imp)
X_D2_imp = imputer.transform(X_D2)
X_D2_scaled = scaler.transform(X_D2_imp)

print("\n" + "=" * 100)
print("TRAINING FINAL TABPFN ON FULL CLEANED MODEL-DEVELOPMENT DATASET")
print("=" * 100)

final_model = build_tabpfn(RANDOM_STATE)
final_model.fit(np.asarray(X_D1_scaled, dtype=np.float32), np.asarray(y_D1.values, dtype=np.float32))


def predict_scaled(X_scaled_input):
    pred = final_model.predict(np.asarray(X_scaled_input, dtype=np.float32))
    return np.asarray(pred, dtype=float).reshape(-1)


def predict_original_df(X_original_df):
    X_original_df = pd.DataFrame(X_original_df, columns=FEATURES)
    X_imp = imputer.transform(X_original_df)
    X_scaled = scaler.transform(X_imp)
    return predict_scaled(X_scaled)


y_D2_pred = predict_scaled(X_D2_scaled)
external_metrics = calculate_metrics(y_D2, y_D2_pred)

pd.DataFrame([{
    "Model": "TabPFN",
    "Dataset": "No-overlap external validation dataset",
    "External_Rows": len(D2),
    **external_metrics
}]).to_csv(os.path.join(TABLE_DIR, "Table_4A_Final_TabPFN_External_Performance_Check.csv"), index=False)

pd.DataFrame({
    "Actual": y_D2.values,
    "Predicted": y_D2_pred,
    "Residual": y_D2.values - y_D2_pred,
    "Absolute_Error": np.abs(y_D2.values - y_D2_pred),
    "Absolute_Percentage_Error_%": np.abs((y_D2.values - y_D2_pred) / np.maximum(np.abs(y_D2.values), 1e-8)) * 100,
}).to_csv(os.path.join(PRED_DIR, "Final_TabPFN_Full_External_Predictions.csv"), index=False)

print("\nFinal TabPFN external performance:")
print(pd.DataFrame([external_metrics]).round(4))

# ============================================================
# 5. KERNEL SHAP ON FULL EXTERNAL DATASET
# ============================================================

print("\n" + "=" * 100)
print("RUNNING KERNEL SHAP ON FULL NO-OVERLAP EXTERNAL VALIDATION DATASET")
print("=" * 100)

background_idx = stratified_background_by_target(
    y=y_D1.values,
    n_samples=min(BACKGROUND_SAMPLE_SIZE, len(X_D1_scaled)),
    n_bins=12,
    random_state=RANDOM_STATE,
)
background_scaled = X_D1_scaled[background_idx]

explain_idx = np.arange(len(X_D2_scaled), dtype=int) if EXPLAIN_FULL_EXTERNAL_DATASET else np.arange(min(120, len(X_D2_scaled)))
X_explain_scaled = X_D2_scaled[explain_idx]
X_explain_original = X_D2.iloc[explain_idx].reset_index(drop=True)
y_explain = y_D2.iloc[explain_idx].reset_index(drop=True)

print("Background samples:", background_scaled.shape)
print("Explained external rows:", X_explain_scaled.shape)
print("Kernel SHAP nsamples:", KERNEL_SHAP_NSAMPLES)
print("SHAP batch size:", SHAP_BATCH_SIZE)

pd.DataFrame([
    {"Setting": "Explanation method", "Value": "Kernel SHAP"},
    {"Setting": "Final model", "Value": "TabPFN"},
    {"Setting": "Training data", "Value": "Full cleaned model-development dataset"},
    {"Setting": "Explained data", "Value": "Full non-overlapping external validation dataset"},
    {"Setting": "Full model-development rows", "Value": len(X_D1_scaled)},
    {"Setting": "Full external rows", "Value": len(X_D2_scaled)},
    {"Setting": "Explained external rows", "Value": len(X_explain_scaled)},
    {"Setting": "Background samples", "Value": len(background_scaled)},
    {"Setting": "Kernel SHAP nsamples", "Value": KERNEL_SHAP_NSAMPLES},
]).to_csv(os.path.join(TABLE_DIR, "Table_4B_Kernel_SHAP_Explanation_Settings.csv"), index=False)

explainer = shap.KernelExplainer(predict_scaled, np.asarray(background_scaled, dtype=np.float32))
checkpoint_path = os.path.join(CHECKPOINT_DIR, "checkpoint_kernel_shap_values_full_external.npy")

if os.path.exists(checkpoint_path):
    shap_values = np.load(checkpoint_path)
    print("Loaded checkpoint:", checkpoint_path, shap_values.shape)
    if shap_values.shape != (len(X_explain_scaled), len(FEATURES)):
        print("Checkpoint shape mismatch. Recomputing from start.")
        shap_values = np.full((len(X_explain_scaled), len(FEATURES)), np.nan, dtype=float)
else:
    shap_values = np.full((len(X_explain_scaled), len(FEATURES)), np.nan, dtype=float)

start_time = time.perf_counter()
for start in range(0, len(X_explain_scaled), SHAP_BATCH_SIZE):
    end = min(start + SHAP_BATCH_SIZE, len(X_explain_scaled))
    if np.all(np.isfinite(shap_values[start:end])):
        print(f"Skipping completed batch {start}:{end}")
        continue

    batch_start = time.perf_counter()
    X_batch = np.asarray(X_explain_scaled[start:end], dtype=np.float32)
    print(f"\nExplaining external rows {start + 1} to {end} of {len(X_explain_scaled)}...")
    batch_shap = explainer.shap_values(X_batch, nsamples=KERNEL_SHAP_NSAMPLES)
    batch_shap = np.asarray(batch_shap)
    if batch_shap.ndim == 3:
        batch_shap = batch_shap[:, :, 0]
    if batch_shap.shape != (end - start, len(FEATURES)):
        raise ValueError(f"Unexpected SHAP shape: {batch_shap.shape}")
    shap_values[start:end, :] = batch_shap
    np.save(checkpoint_path, shap_values)

    completed = np.sum(np.all(np.isfinite(shap_values), axis=1))
    elapsed = time.perf_counter() - start_time
    batch_time = time.perf_counter() - batch_start
    remaining_batches = int(np.ceil((len(X_explain_scaled) - completed) / SHAP_BATCH_SIZE))
    eta = remaining_batches * batch_time
    print(f"Completed {completed}/{len(X_explain_scaled)} | batch={batch_time/60:.2f} min | elapsed={elapsed/60:.2f} min | ETA≈{eta/60:.2f} min")

if not np.all(np.isfinite(shap_values)):
    missing = np.where(~np.all(np.isfinite(shap_values), axis=1))[0]
    raise RuntimeError(f"SHAP incomplete. Missing rows: {missing[:20]}")

print("\nFull external SHAP values shape:", shap_values.shape)

shap_values_df = pd.DataFrame(shap_values, columns=FEATURES)
shap_values_df.insert(0, "External_Row_Index", explain_idx)
shap_values_df.to_csv(os.path.join(TABLE_DIR, "Table_4C_TabPFN_Kernel_SHAP_Values_Full_External.csv"), index=False)

X_explain_export = X_explain_original.copy()
X_explain_export.insert(0, "External_Row_Index", explain_idx)
X_explain_export[TARGET] = y_explain.values
X_explain_export.to_csv(os.path.join(TABLE_DIR, "Table_4D_External_Feature_Values_Used_For_Kernel_SHAP.csv"), index=False)

mean_abs_shap = np.abs(shap_values).mean(axis=0)
mean_shap = shap_values.mean(axis=0)
std_abs_shap = np.abs(shap_values).std(axis=0)

shap_importance_df = pd.DataFrame({
    "Feature": FEATURES,
    "Feature_Label": [DISPLAY_LABELS[f] for f in FEATURES],
    "Mean_Absolute_SHAP": mean_abs_shap,
    "Mean_SHAP": mean_shap,
    "Std_Absolute_SHAP": std_abs_shap,
    "Explanation_Method": "Kernel SHAP",
    "Final_Model": "TabPFN",
    "Explained_External_Rows": len(X_explain_scaled),
    "Background_Samples": len(background_scaled),
    "Kernel_SHAP_NSAMPLES": KERNEL_SHAP_NSAMPLES,
}).sort_values(by="Mean_Absolute_SHAP", ascending=False).reset_index(drop=True)
shap_importance_df["Rank_SHAP"] = np.arange(1, len(shap_importance_df) + 1)
shap_importance_df.to_csv(os.path.join(TABLE_DIR, "Table_4E_TabPFN_Kernel_SHAP_Feature_Importance_Full_External.csv"), index=False)
print("\nKernel SHAP feature importance:")
print(shap_importance_df.round(4))

# ============================================================
# 6. PDP/ICE
# ============================================================

def compute_pdp_ice_original(predict_function, X_reference, feature, grid_points=35, ice_samples=50, random_state=42):
    X_ref = X_reference.copy().reset_index(drop=True)
    feature_values = X_ref[feature].values.astype(float)
    grid = np.linspace(np.percentile(feature_values, 2), np.percentile(feature_values, 98), grid_points)
    rng = np.random.default_rng(random_state)
    n_samples = min(ice_samples, len(X_ref))
    sample_idx = rng.choice(len(X_ref), size=n_samples, replace=False)
    ice_values = []
    for idx in sample_idx:
        X_temp = pd.concat([X_ref.iloc[[idx]].copy()] * grid_points, ignore_index=True)
        X_temp[feature] = grid
        ice_values.append(predict_function(X_temp[FEATURES]))
    ice_values = np.asarray(ice_values).T
    pdp_values = ice_values.mean(axis=1)
    return grid, ice_values, pdp_values, sample_idx

# ============================================================
# 7. SEPARATE SHAP + PDP/ICE FIGURES
#    Full non-overlapping external dataset, Kernel SHAP, paper-style plots
# ============================================================

def get_shap_order():
    """Return SHAP feature ranking from highest to lowest mean |SHAP|."""
    feature_order = np.argsort(mean_abs_shap)[::-1]
    ordered_features = [FEATURES[i] for i in feature_order]
    ordered_labels = [DISPLAY_LABELS[f] for f in ordered_features]
    ordered_importance = mean_abs_shap[feature_order]
    return feature_order, ordered_features, ordered_labels, ordered_importance


def plot_shap_global_importance_separate():
    """
    Separate SHAP global feature-importance bar plot.
    This follows the journal-style panel: horizontal bars + value labels.
    """
    _, ordered_features, ordered_labels, ordered_importance = get_shap_order()

    fig, ax = plt.subplots(figsize=(7.8, 5.8), dpi=300)
    y_pos = np.arange(len(ordered_labels))

    ax.barh(
        y_pos,
        ordered_importance,
        height=0.62,
        color=SHAP_BAR_COLOR,
        edgecolor="black",
        linewidth=0.85,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(ordered_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP value| (MPa)")
    ax.set_ylabel("")

    style_axis(ax)

    max_imp = max(float(np.nanmax(ordered_importance)), 1e-8)
    ax.set_xlim(0, max_imp * 1.18)
    for i, value in enumerate(ordered_importance):
        ax.text(
            value + max_imp * 0.018,
            i,
            f"{value:.3f}",
            va="center",
            ha="left",
            fontsize=10,
        )

    plt.tight_layout()
    save_figure(fig, "Figure_4A_TabPFN_Kernel_SHAP_Global_Importance_Full_External_No_Title")
    plt.close(fig)


def plot_shap_beeswarm_custom_separate():
    """
    Separate custom SHAP beeswarm-style scatter plot.
    The x-axis is the SHAP value and color represents normalized original feature value.
    This avoids relying on shap.summary_plot layout and gives stable publication styling.
    """
    feature_order, ordered_features, ordered_labels, _ = get_shap_order()

    fig, ax = plt.subplots(figsize=(8.8, 6.4), dpi=300)
    rng = np.random.default_rng(RANDOM_STATE)

    last_scatter = None
    for rank, feature_idx in enumerate(feature_order):
        feature = FEATURES[feature_idx]
        shap_feature = shap_values[:, feature_idx]
        feature_values = X_explain_original[feature].values.astype(float)

        if np.nanmax(feature_values) > np.nanmin(feature_values):
            color_values = (feature_values - np.nanmin(feature_values)) / (np.nanmax(feature_values) - np.nanmin(feature_values))
        else:
            color_values = np.zeros_like(feature_values)

        # density-like jitter for a clean beeswarm appearance
        y_jitter = rng.normal(loc=rank, scale=0.075, size=len(shap_feature))

        last_scatter = ax.scatter(
            shap_feature,
            y_jitter,
            c=color_values,
            cmap=SUMMARY_CMAP,
            s=34,
            alpha=0.82,
            edgecolor="black",
            linewidth=0.22,
        )

    ax.axvline(0, color=ZERO_LINE_COLOR, linestyle="--", linewidth=1.1)
    ax.set_yticks(np.arange(len(ordered_labels)))
    ax.set_yticklabels(ordered_labels)
    ax.invert_yaxis()
    ax.set_xlabel("SHAP value impact on predicted strength (MPa)")
    ax.set_ylabel("")

    style_axis(ax)

    cbar = fig.colorbar(last_scatter, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Normalized feature value")
    cbar.ax.tick_params(labelsize=10)
    cbar.ax.text(1.8, 0.98, "High", transform=cbar.ax.transAxes, ha="left", va="top", fontsize=10)
    cbar.ax.text(1.8, 0.02, "Low", transform=cbar.ax.transAxes, ha="left", va="bottom", fontsize=10)

    plt.tight_layout()
    save_figure(fig, "Figure_4B_TabPFN_Kernel_SHAP_Beeswarm_Full_External_No_Title")
    plt.close(fig)


def add_rug_marks(ax, x_values, n_rugs=18, color="black"):
    """
    Add rug marks at the bottom of PDP/ICE plots using original feature values.
    The rug shows where real external-validation samples are located.
    """
    x_values = np.asarray(x_values, dtype=float)
    x_values = x_values[np.isfinite(x_values)]
    if len(x_values) == 0:
        return

    if len(np.unique(x_values)) <= n_rugs:
        rug_points = np.unique(x_values)
    else:
        rug_points = np.percentile(x_values, np.linspace(5, 95, n_rugs))

    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    rug_bottom = y_min + 0.025 * y_range
    rug_top = y_min + 0.085 * y_range

    for rx in rug_points:
        ax.plot(
            [rx, rx],
            [rug_bottom, rug_top],
            color=color,
            lw=1.15,
            solid_capstyle="butt",
            alpha=0.80,
            zorder=4,
        )


def plot_pdp_ice_combined_top_features():
    """
    Combined 2x2 PDP/ICE plot for the top SHAP-ranked features.
    The four most important features are shown together in one figure.
    """
    _, ordered_features, _, _ = get_shap_order()
    top_pdp_features = ordered_features[:TOP_FEATURES_FOR_PDP]

    pdp_rows, ice_rows, summary_rows = [], [], []
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 10.2), dpi=300)
    axes = axes.flatten()
    panel_letters = ["(a)", "(b)", "(c)", "(d)"]

    for ax, feature, panel_letter in zip(axes, top_pdp_features, panel_letters):
        grid, ice_values, pdp_values, sample_idx = compute_pdp_ice_original(
            predict_function=predict_original_df,
            X_reference=X_D2[FEATURES],
            feature=feature,
            grid_points=PDP_GRID_POINTS,
            ice_samples=ICE_SAMPLES,
            random_state=RANDOM_STATE,
        )

        for i in range(ice_values.shape[1]):
            for g, pred_val in zip(grid, ice_values[:, i]):
                ice_rows.append({
                    "Feature": feature,
                    "ICE_Sample_Index": int(sample_idx[i]),
                    "Grid_Value": g,
                    "ICE_Predicted_Strength": pred_val,
                })

        for g, p in zip(grid, pdp_values):
            pdp_rows.append({
                "Feature": feature,
                "Grid_Value": g,
                "PDP_Value": p,
            })

        for i in range(ice_values.shape[1]):
            ax.plot(
                grid,
                ice_values[:, i],
                color=ICE_COLOR,
                linewidth=0.85,
                alpha=0.45,
                zorder=1,
            )

        ax.plot(
            grid,
            pdp_values,
            color=PDP_COLOR,
            linewidth=2.8,
            zorder=3,
        )

        add_rug_marks(ax, X_D2[feature].values)
        ax.set_xlabel(DISPLAY_LABELS_UNITS[feature])
        ax.set_ylabel("Predicted strength (MPa)")
        style_axis(ax)
        ax.text(0.02, 0.98, panel_letter, transform=ax.transAxes, ha="left", va="top", fontsize=13, fontweight="bold")

        summary_rows.append({
            "Feature": feature,
            "Feature_Label": DISPLAY_LABELS[feature],
            "Panel": panel_letter,
            "Grid_Points": PDP_GRID_POINTS,
            "ICE_Samples": ICE_SAMPLES,
        })

    # Hide any unused axes if TOP_FEATURES_FOR_PDP < 4
    for j in range(len(top_pdp_features), len(axes)):
        axes[j].axis("off")

    legend_handles = [
        plt.Line2D([0], [0], color=PDP_COLOR, linewidth=2.8, label="PDP"),
        plt.Line2D([0], [0], color=ICE_COLOR, linewidth=1.2, alpha=0.60, label="ICE"),
        plt.Line2D([0], [0], color="black", linewidth=1.2, label="Data rug"),
    ]
    fig.legend(handles=legend_handles, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.01), fontsize=12, handlelength=2.8)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, "Figure_4C_TabPFN_Combined_PDP_ICE_Top4_Full_External_No_Title")
    plt.close(fig)

    pd.DataFrame(pdp_rows).to_csv(
        os.path.join(TABLE_DIR, "Table_4H_TabPFN_PDP_Top_Features_Full_External.csv"),
        index=False,
    )
    pd.DataFrame(ice_rows).to_csv(
        os.path.join(TABLE_DIR, "Table_4I_TabPFN_ICE_Top_Features_Full_External.csv"),
        index=False,
    )
    pd.DataFrame(summary_rows).to_csv(
        os.path.join(TABLE_DIR, "Table_4P_TabPFN_Combined_PDP_ICE_Figure_Summary.csv"),
        index=False,
    )


# Run separate plots for the manuscript
plot_shap_global_importance_separate()
plot_shap_beeswarm_custom_separate()
plot_pdp_ice_combined_top_features()

# ============================================================
# 8. RESERVED FOR OPTIONAL SHAP FIGURES
#    The main beeswarm is generated above as a custom separate plot.
# ============================================================

# ============================================================
# 9. SHAP DEPENDENCE PLOTS
# ============================================================

if RUN_SHAP_DEPENDENCE_PLOTS:
    top_dependence_features = shap_importance_df["Feature"].head(TOP_FEATURES_FOR_DEPENDENCE).tolist()
    rows = []
    for feature in top_dependence_features:
        feature_idx = FEATURES.index(feature)
        fig, ax = plt.subplots(figsize=(6.8, 5.2))
        scatter = ax.scatter(
            X_explain_original[feature], shap_values[:, feature_idx],
            c=X_explain_original[feature], cmap=DEPENDENCE_CMAP,
            s=48, alpha=0.82, edgecolor="black", linewidth=0.25
        )
        ax.axhline(0, color=ZERO_LINE_COLOR, linestyle="--", linewidth=1.1)
        ax.set_xlabel(DISPLAY_LABELS_UNITS[feature])
        ax.set_ylabel("SHAP value (MPa)")
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label(DISPLAY_LABELS[feature])
        style_axis(ax)
        plt.tight_layout()
        safe_feature = feature.replace(" ", "_").replace("/", "_")
        fname = f"Figure_4C_TabPFN_Kernel_SHAP_Dependence_{safe_feature}_Full_External_No_Title"
        save_figure(fig, fname)
        plt.close(fig)
        rows.append({"Feature": feature, "Feature_Label": DISPLAY_LABELS[feature], "Figure_File": fname})
    pd.DataFrame(rows).to_csv(os.path.join(TABLE_DIR, "Table_4J_TabPFN_SHAP_Dependence_Figure_Summary.csv"), index=False)

# ============================================================
# 10. PERMUTATION IMPORTANCE
# ============================================================

class FinalTabPFNPipeline(BaseEstimator, RegressorMixin):
    def __init__(self, model=None, imputer=None, scaler=None, features=None):
        self.model = model
        self.imputer = imputer
        self.scaler = scaler
        self.features = features

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        X_df = X[self.features].copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.features)
        X_imp = self.imputer.transform(X_df)
        X_scaled = self.scaler.transform(X_imp)
        pred = self.model.predict(np.asarray(X_scaled, dtype=np.float32))
        return np.asarray(pred, dtype=float).reshape(-1)

pipeline_model = FinalTabPFNPipeline(model=final_model, imputer=imputer, scaler=scaler, features=FEATURES)

if RUN_PERMUTATION_IMPORTANCE:
    print("\n" + "=" * 100)
    print("RUNNING PERMUTATION IMPORTANCE ON FULL EXTERNAL DATASET")
    print("=" * 100)
    perm_result = permutation_importance(
        pipeline_model, X_D2[FEATURES], y_D2,
        scoring="r2", n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE, n_jobs=1,
    )
    perm_importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Feature_Label": [DISPLAY_LABELS[f] for f in FEATURES],
        "Permutation_Importance_R2_Mean_Decrease": perm_result.importances_mean,
        "Permutation_Importance_R2_Std": perm_result.importances_std,
        "Permutation_Repeats": PERMUTATION_REPEATS,
    }).sort_values(by="Permutation_Importance_R2_Mean_Decrease", ascending=False).reset_index(drop=True)
    perm_importance_df["Rank_Permutation"] = np.arange(1, len(perm_importance_df) + 1)
    perm_importance_df.to_csv(os.path.join(TABLE_DIR, "Table_4F_TabPFN_Permutation_Importance_Full_External.csv"), index=False)
    print("\nPermutation importance:")
    print(perm_importance_df.round(4))

    fig, ax = plt.subplots(figsize=(8.4, 5.8))
    plot_perm = perm_importance_df.sort_values(by="Permutation_Importance_R2_Mean_Decrease", ascending=True)
    ax.barh(
        plot_perm["Feature_Label"], plot_perm["Permutation_Importance_R2_Mean_Decrease"],
        xerr=plot_perm["Permutation_Importance_R2_Std"], color=PERM_COLOR,
        edgecolor="black", linewidth=0.8, capsize=3,
    )
    max_perm = max(plot_perm["Permutation_Importance_R2_Mean_Decrease"].max(), 1e-8)
    for i, value in enumerate(plot_perm["Permutation_Importance_R2_Mean_Decrease"]):
        ax.text(value + max_perm * 0.02, i, f"{value:.3f}", va="center", fontsize=10)
    ax.set_xlabel("Decrease in R² after feature permutation")
    ax.set_ylabel("")
    style_axis(ax)
    plt.tight_layout()
    save_figure(fig, "Figure_4F_TabPFN_Permutation_Importance_Full_External_No_Title")
    plt.close(fig)

# ============================================================
# 11. LOCO + ALE
# ============================================================

def compute_ale_1d(predict_function, X_reference, feature, n_bins=8):
    X_ref = X_reference.copy().reset_index(drop=True)
    x_values = X_ref[feature].values.astype(float)
    bin_edges = np.unique(np.quantile(x_values, np.linspace(0, 1, n_bins + 1)))
    if len(bin_edges) < 3:
        raise ValueError(f"Not enough unique bin edges for feature: {feature}")
    ale_effects, bin_centers, bin_counts = [], [], []
    for i in range(len(bin_edges) - 1):
        lower, upper = bin_edges[i], bin_edges[i + 1]
        mask = (x_values >= lower) & (x_values <= upper) if i == len(bin_edges) - 2 else (x_values >= lower) & (x_values < upper)
        if np.sum(mask) == 0:
            continue
        X_lower = X_ref.loc[mask].copy()
        X_upper = X_ref.loc[mask].copy()
        X_lower[feature] = lower
        X_upper[feature] = upper
        local_effect = np.mean(predict_function(X_upper[FEATURES]) - predict_function(X_lower[FEATURES]))
        ale_effects.append(local_effect)
        bin_centers.append((lower + upper) / 2)
        bin_counts.append(np.sum(mask))
    ale_effects = np.asarray(ale_effects)
    bin_centers = np.asarray(bin_centers)
    bin_counts = np.asarray(bin_counts)
    accumulated = np.cumsum(ale_effects)
    centered_ale = accumulated - np.average(accumulated, weights=bin_counts)
    return pd.DataFrame({"Feature": feature, "Bin_Center": bin_centers, "ALE": centered_ale, "Count": bin_counts})


def run_loco_analysis():
    print("\n" + "=" * 100)
    print("RUNNING LOCO FEATURE-REMOVAL ANALYSIS")
    print("=" * 100)
    baseline_rmse = external_metrics["RMSE"]
    rows = []
    for removed_feature in FEATURES:
        remaining = [f for f in FEATURES if f != removed_feature]
        imp = SimpleImputer(strategy="median")
        sca = StandardScaler()
        X_train_scaled = sca.fit_transform(imp.fit_transform(X_D1[remaining]))
        X_test_scaled = sca.transform(imp.transform(X_D2[remaining]))
        model = build_tabpfn(random_state=RANDOM_STATE)
        model.fit(np.asarray(X_train_scaled, dtype=np.float32), np.asarray(y_D1.values, dtype=np.float32))
        pred = np.asarray(model.predict(np.asarray(X_test_scaled, dtype=np.float32)), dtype=float).reshape(-1)
        loco_rmse = rmse(y_D2, pred)
        delta_rmse = loco_rmse - baseline_rmse
        rows.append({
            "Removed_Feature": removed_feature,
            "Removed_Feature_Label": DISPLAY_LABELS[removed_feature],
            "Baseline_RMSE": baseline_rmse,
            "LOCO_RMSE": loco_rmse,
            "Delta_RMSE": delta_rmse,
        })
        print(f"Removed {removed_feature}: LOCO RMSE = {loco_rmse:.4f}, Delta RMSE = {delta_rmse:.4f}")
    loco_df = pd.DataFrame(rows).sort_values(by="Delta_RMSE", ascending=False).reset_index(drop=True)
    loco_df["Rank_LOCO"] = np.arange(1, len(loco_df) + 1)
    loco_df.to_csv(os.path.join(TABLE_DIR, "Table_4K_TabPFN_LOCO_Feature_Removal_Full_External.csv"), index=False)
    return loco_df


def plot_loco_ale(loco_df):
    top_ale_features = shap_importance_df["Feature"].head(TOP_FEATURES_FOR_ALE).tolist()
    ale_tables = []
    for feature in top_ale_features:
        ale_tables.append(compute_ale_1d(predict_original_df, X_D2[FEATURES], feature, ALE_BINS))
    ale_df = pd.concat(ale_tables, ignore_index=True)
    ale_df.to_csv(os.path.join(TABLE_DIR, "Table_4L_TabPFN_ALE_Top_Features_Full_External.csv"), index=False)

    fig = plt.figure(figsize=(15.8, 8.4), dpi=300)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1, 1], height_ratios=[1, 1], wspace=0.34, hspace=0.46)
    ax0 = fig.add_subplot(gs[:, 0])
    labels = loco_df["Removed_Feature_Label"].values
    delta = loco_df["Delta_RMSE"].values
    ax0.barh(labels, delta, color=LOCO_COLORS[:len(delta)], edgecolor="black", linewidth=0.8)
    ax0.invert_yaxis()
    min_delta = min(np.nanmin(delta), 0)
    max_delta = max(np.nanmax(delta), 1e-8)
    if min_delta < 0:
        ax0.axvline(0, color=ZERO_LINE_COLOR, linestyle="--", linewidth=1.0)
    ax0.set_xlim(min_delta * 1.18 if min_delta < 0 else 0, max_delta * 1.22)
    for i, v in enumerate(delta):
        off = max_delta * 0.025
        ax0.text(v + off if v >= 0 else v - off, i, f"{v:.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=10)
    ax0.set_xlabel("Change in RMSE after feature removal (MPa)")
    ax0.set_ylabel("Removed variable")
    ax0.text(-0.16, 1.04, "(a)", transform=ax0.transAxes, fontsize=15, fontweight="bold", ha="left", va="bottom")
    style_axis(ax0)

    axes = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])]
    for ax, feature, letter, color in zip(axes, top_ale_features, ["b", "c", "d", "e"], ALE_COLORS):
        temp = ale_df[ale_df["Feature"] == feature]
        ax.plot(temp["Bin_Center"], temp["ALE"], color=color, marker="o", markersize=6, linewidth=2.3, markeredgecolor="black", markeredgewidth=0.55)
        ax.axhline(0, color=ZERO_LINE_COLOR, linestyle="--", linewidth=1.2, alpha=0.75)
        ax.set_xlabel(DISPLAY_LABELS_UNITS[feature])
        ax.set_ylabel("ALE effect (MPa)")
        ax.text(-0.14, 1.04, f"({letter})", transform=ax.transAxes, fontsize=15, fontweight="bold", ha="left", va="bottom")
        style_axis(ax)
    plt.tight_layout()
    save_figure(fig, "Figure_4G_TabPFN_LOCO_ALE_Full_External_No_Title")
    plt.close(fig)
    return ale_df

if RUN_LOCO_ALE:
    loco_df = run_loco_analysis()
    print("\nLOCO ranking:")
    print(loco_df.round(4))
    ale_df = plot_loco_ale(loco_df)

# ============================================================
# 12. COMBINED RANKING TABLES + NOTES
# ============================================================

combined_df = shap_importance_df.copy()
if RUN_PERMUTATION_IMPORTANCE:
    combined_df = combined_df.merge(perm_importance_df, on=["Feature", "Feature_Label"], how="left")
if RUN_LOCO_ALE:
    combined_df = combined_df.merge(loco_df, left_on="Feature", right_on="Removed_Feature", how="left")

ordered_cols = [
    "Feature", "Feature_Label", "Mean_Absolute_SHAP", "Mean_SHAP", "Std_Absolute_SHAP", "Rank_SHAP",
    "Permutation_Importance_R2_Mean_Decrease", "Permutation_Importance_R2_Std", "Rank_Permutation",
    "Delta_RMSE", "Rank_LOCO", "Explanation_Method", "Final_Model", "Explained_External_Rows",
    "Background_Samples", "Kernel_SHAP_NSAMPLES"
]
combined_df = combined_df[[c for c in ordered_cols if c in combined_df.columns]]
combined_df.to_csv(os.path.join(TABLE_DIR, "Table_4M_Combined_SHAP_Permutation_LOCO_Ranking_Full_External.csv"), index=False)

pd.DataFrame([
    {"Point": "Final predictive model", "Description": "TabPFN was trained on the full cleaned model-development dataset and evaluated on the full non-overlapping external validation dataset."},
    {"Point": "Main SHAP explanation method", "Description": "Kernel SHAP was used as a model-agnostic method to approximate Shapley-based feature attributions for the final TabPFN model."},
    {"Point": "Reason for Kernel SHAP", "Description": "The official TabPFN-extension Shapley calculation was computationally expensive for explaining every external validation row. Kernel SHAP allowed all external rows to be explained."},
    {"Point": "Explained rows", "Description": f"All {len(X_explain_scaled)} rows of the no-overlap external validation dataset were explained."},
    {"Point": "Supporting interpretation", "Description": "PDP/ICE, permutation importance, LOCO, and ALE were computed to support and cross-check the SHAP interpretation."},
]).to_csv(os.path.join(TABLE_DIR, "Table_4N_TabPFN_Kernel_SHAP_Explainability_Method_Note.csv"), index=False)

pd.DataFrame([
    {"Figure": "Figure_4A_TabPFN_Kernel_SHAP_Global_Importance_Full_External_No_Title", "Recommended_Use": "Main manuscript", "Purpose": "Separate SHAP global feature-importance bar plot"},
    {"Figure": "Figure_4B_TabPFN_Kernel_SHAP_Beeswarm_Full_External_No_Title", "Recommended_Use": "Main manuscript", "Purpose": "Separate custom SHAP beeswarm plot for all external rows"},
    {"Figure": "Figure_4C_TabPFN_Combined_PDP_ICE_Top4_Full_External_No_Title", "Recommended_Use": "Main or supplementary", "Purpose": "Combined 2×2 PDP/ICE figure with data-rug marks for the top four SHAP-ranked features"},
    {"Figure": "Figure_4C_TabPFN_Kernel_SHAP_Dependence_<Feature>_Full_External_No_Title", "Recommended_Use": "Supplementary", "Purpose": "Individual SHAP dependence plots"},
    {"Figure": "Figure_4F_TabPFN_Permutation_Importance_Full_External_No_Title", "Recommended_Use": "Main or supplementary", "Purpose": "Independent feature importance by external-data permutation"},
    {"Figure": "Figure_4G_TabPFN_LOCO_ALE_Full_External_No_Title", "Recommended_Use": "Supplementary", "Purpose": "LOCO and ALE response curves"},
]).to_csv(os.path.join(TABLE_DIR, "Table_4O_TabPFN_Explainability_Figure_Summary.csv"), index=False)

print("\n" + "=" * 100)
print("FINAL TABPFN KERNEL SHAP EXPLAINABILITY COMPLETED")
print("=" * 100)
print("Results saved in:", OUTPUT_DIR)
print("\nMain tables to send me:")
print("1. Table_4A_Final_TabPFN_External_Performance_Check.csv")
print("2. Table_4E_TabPFN_Kernel_SHAP_Feature_Importance_Full_External.csv")
print("3. Table_4F_TabPFN_Permutation_Importance_Full_External.csv")
print("4. Table_4M_Combined_SHAP_Permutation_LOCO_Ranking_Full_External.csv")
print("\nMain figures to use/check:")
print("1. Figure_4A_TabPFN_Kernel_SHAP_Global_Importance_Full_External_No_Title.png")
print("2. Figure_4B_TabPFN_Kernel_SHAP_Beeswarm_Full_External_No_Title.png")
print("3. Figure_4C_TabPFN_Combined_PDP_ICE_Top4_Full_External_No_Title.png")
print("4. Figure_4F_TabPFN_Permutation_Importance_Full_External_No_Title.png")
print("\nOptional supplementary:")
print("5. Figure_4C_TabPFN_Kernel_SHAP_Dependence_<Feature>_Full_External_No_Title.png")
print("6. Figure_4G_TabPFN_LOCO_ALE_Full_External_No_Title.png")