# ============================================================
# PAPER STEP 1 FINAL CLEAN VERSION
# DATA DESCRIPTION + CLEANING + KDE + PCC + VIF/TOL
#
# Main changes:
# 1. No main title inside any plot.
# 2. No "Output relation" label.
# 3. No black border around Strength.
# 4. Strength appears like all other variables.
# 5. File names identify D1 clean / D2 external.
# 6. Violin/box plots removed.
# ============================================================

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression


# ============================================================
# 1. Configuration
# ============================================================

from pathlib import Path

# Repository root directory
ROOT = Path(__file__).resolve().parents[1]

# Input datasets
D1_PATH = ROOT / "data" / "raw" / "D1_2171.csv"
D2_PATH = ROOT / "data" / "raw" / "D2_1030.csv"

# Output directories
OUTPUT_DIR = ROOT / "results" / "01_data_preparation"

FIGURE_DIR = OUTPUT_DIR / "Figures"
TABLE_DIR = OUTPUT_DIR / "Tables"
DATA_DIR = OUTPUT_DIR / "Clean_Datasets"

# Create directories
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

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

# Strength first only in KDE so it is easy for you to see.
KDE_COLUMNS = [TARGET] + FEATURES

# Strength last in PCC matrix so its correlation with all inputs appears in the last row.
PCC_COLUMNS = FEATURES + [TARGET]

DROP_COLUMNS = ["Source"]

IQR_FACTOR = 1.5

REMOVE_D2_FEATURE_OVERLAP_WITH_D1 = True
ROUND_DECIMALS = 6

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 12
plt.rcParams["axes.linewidth"] = 1.2
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.unicode_minus"] = False

palette = sns.color_palette("Set2", n_colors=len(KDE_COLUMNS))
color_map = {col: palette[i] for i, col in enumerate(KDE_COLUMNS)}

units = {
    "Cement": "kg/m³",
    "BFS": "kg/m³",
    "Fly ash": "kg/m³",
    "Water": "kg/m³",
    "Superplasticizer": "kg/m³",
    "Coarse aggregate": "kg/m³",
    "Fine aggregate": "kg/m³",
    "Age": "days",
    "Strength": "MPa"
}


# ============================================================
# 2. Load Datasets
# ============================================================

def load_dataset(path, dataset_name):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    for col in DROP_COLUMNS:
        if col in df.columns:
            df = df.drop(columns=[col])

    df = df[ALL_COLUMNS].copy()
    df = df.replace([np.inf, -np.inf], np.nan)

    original_rows = len(df)
    df = df.dropna(subset=ALL_COLUMNS).reset_index(drop=True)

    print(f"{dataset_name} original rows: {original_rows}")
    print(f"{dataset_name} rows after missing-value removal: {len(df)}")

    return df


D1_raw = load_dataset(D1_PATH, "D1")
D2_raw = load_dataset(D2_PATH, "D2")


# ============================================================
# 3. Data Audit
# ============================================================

def data_audit(df, dataset_name):
    rows = []

    for col in ALL_COLUMNS:
        rows.append({
            "Dataset": dataset_name,
            "Variable": col,
            "Missing_Count": int(df[col].isna().sum()),
            "Zero_Count": int((df[col] == 0).sum()),
            "Negative_Count": int((df[col] < 0).sum()),
            "Min": df[col].min(),
            "Max": df[col].max()
        })

    return pd.DataFrame(rows)


audit_df = pd.concat([
    data_audit(D1_raw, "D1_raw"),
    data_audit(D2_raw, "D2_raw")
], ignore_index=True)

audit_df.to_csv(
    os.path.join(TABLE_DIR, "Data_Audit_Raw_D1_D2.csv"),
    index=False
)


# ============================================================
# 4. IQR Cleaning for D1 Only
# ============================================================

def remove_iqr_outliers(data, columns, factor=1.5):
    df = data.copy()
    mask = np.ones(len(df), dtype=bool)

    report = []

    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - factor * iqr
        upper = q3 + factor * iqr

        col_mask = (df[col] >= lower) & (df[col] <= upper)

        report.append({
            "Variable": col,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "Lower_Bound": lower,
            "Upper_Bound": upper,
            "Potential_Outliers": int((~col_mask).sum())
        })

        mask = mask & col_mask

    cleaned_df = df.loc[mask].reset_index(drop=True)
    report_df = pd.DataFrame(report)

    return cleaned_df, report_df


D1_iqr, D1_iqr_report = remove_iqr_outliers(
    data=D1_raw,
    columns=ALL_COLUMNS,
    factor=IQR_FACTOR
)

print("\n" + "=" * 100)
print("D1 IQR CLEANING")
print("=" * 100)
print("D1 raw rows:", len(D1_raw))
print("D1 after IQR rows:", len(D1_iqr))
print("Rows removed:", len(D1_raw) - len(D1_iqr))
print("Removed percentage:", round((len(D1_raw) - len(D1_iqr)) / len(D1_raw) * 100, 2), "%")

D1_iqr_report.to_csv(
    os.path.join(TABLE_DIR, "D1_IQR_Outlier_Report.csv"),
    index=False
)


# ============================================================
# 5. Deduplication
# ============================================================

def deduplicate_by_feature_average_strength(df, dataset_name):
    original_rows = len(df)

    exact_duplicates = int(df[ALL_COLUMNS].duplicated().sum())
    feature_only_duplicates = int(df[FEATURES].duplicated().sum())

    df_no_exact = df.drop_duplicates(subset=ALL_COLUMNS).reset_index(drop=True)

    df_dedup = (
        df_no_exact
        .groupby(FEATURES, as_index=False)
        .agg({TARGET: "mean"})
        .reset_index(drop=True)
    )

    summary = {
        "Dataset": dataset_name,
        "Original_Rows": original_rows,
        "Exact_Feature_Target_Duplicates": exact_duplicates,
        "Feature_Only_Duplicates": feature_only_duplicates,
        "Rows_After_Exact_Duplicate_Removal": len(df_no_exact),
        "Final_Rows_After_Deduplication": len(df_dedup),
        "Total_Rows_Removed": original_rows - len(df_dedup)
    }

    return df_dedup, summary


D1_clean, D1_dedup_summary = deduplicate_by_feature_average_strength(
    D1_iqr,
    "D1_IQR_cleaned"
)

print("\n" + "=" * 100)
print("D1 DEDUPLICATION")
print("=" * 100)
print(pd.DataFrame([D1_dedup_summary]))


# ============================================================
# 6. Remove exact eight-input matches from D2
# ============================================================

def external_overlap_check_and_remove(d1_df, d2_df, round_decimals=6):
    d1_feature_target = d1_df[ALL_COLUMNS].round(round_decimals).drop_duplicates()
    d2_feature_target = d2_df[ALL_COLUMNS].round(round_decimals)

    d1_feature = d1_df[FEATURES].round(round_decimals).drop_duplicates()
    d2_feature = d2_df[FEATURES].round(round_decimals)

    feature_target_overlap_mask = d2_feature_target.merge(
        d1_feature_target,
        on=ALL_COLUMNS,
        how="left",
        indicator=True
    )["_merge"].eq("both").values

    feature_only_overlap_mask = d2_feature.merge(
        d1_feature,
        on=FEATURES,
        how="left",
        indicator=True
    )["_merge"].eq("both").values

    if REMOVE_D2_FEATURE_OVERLAP_WITH_D1:
        removal_mask = feature_only_overlap_mask
        removal_rule = "Exact eight-input matches removed"
    else:
        removal_mask = feature_target_overlap_mask
        removal_rule = "Feature-target overlap removed"

    d2_no_overlap = d2_df.loc[~removal_mask].reset_index(drop=True)

    overlap_summary = pd.DataFrame([{
        "External_Dataset": "D2",
        "D2_Original_Rows": len(d2_df),
        "Feature_Target_Overlap_Count": int(feature_target_overlap_mask.sum()),
        "Feature_Target_Overlap_%": feature_target_overlap_mask.sum() / len(d2_df) * 100,
        "Feature_Only_Overlap_Count": int(feature_only_overlap_mask.sum()),
        "Feature_Only_Overlap_%": feature_only_overlap_mask.sum() / len(d2_df) * 100,
        "Removed_Rows": int(removal_mask.sum()),
        "Remaining_Rows": len(d2_no_overlap),
        "Removal_Rule": removal_rule
    }])

    return d2_no_overlap, overlap_summary


D2_no_overlap, D2_overlap_summary = external_overlap_check_and_remove(
    d1_df=D1_clean,
    d2_df=D2_raw,
    round_decimals=ROUND_DECIMALS
)

print("\n" + "=" * 100)
print("D2 EXACT EIGHT-INPUT MATCH REMOVAL")
print("=" * 100)
print(D2_overlap_summary.round(4))

D2_overlap_summary.to_csv(
    os.path.join(TABLE_DIR, "D2_Overlap_Removal_With_D1_Report.csv"),
    index=False
)


# ============================================================
# 7. Deduplicate D2 External Dataset
# ============================================================

D2_clean, D2_dedup_summary = deduplicate_by_feature_average_strength(
    D2_no_overlap,
    "D2_no_overlap"
)

dedup_summary_df = pd.DataFrame([
    D1_dedup_summary,
    D2_dedup_summary
])

dedup_summary_df.to_csv(
    os.path.join(TABLE_DIR, "Deduplication_Summary_D1_D2.csv"),
    index=False
)

print("\n" + "=" * 100)
print("DEDUPLICATION SUMMARY")
print("=" * 100)
print(dedup_summary_df)


# ============================================================
# 8. Save Final Clean Datasets
# ============================================================

D1_clean.to_csv(
    os.path.join(DATA_DIR, "D1_clean_for_modeling.csv"),
    index=False
)

D2_clean.to_csv(
    os.path.join(DATA_DIR, "D2_external_clean_nonoverlapping.csv"),
    index=False
)

print("\nFinal D1 modeling rows:", len(D1_clean))
print("Final D2 external validation rows:", len(D2_clean))


# ============================================================
# 9. Descriptive Statistics
# ============================================================

def descriptive_statistics(df, dataset_name):
    desc = df[ALL_COLUMNS].describe().T

    desc["Skewness"] = df[ALL_COLUMNS].skew()
    desc["Kurtosis"] = df[ALL_COLUMNS].kurtosis()
    desc["Dataset"] = dataset_name

    desc = desc.reset_index().rename(columns={"index": "Variable"})

    cols = ["Dataset", "Variable"] + [
        c for c in desc.columns if c not in ["Dataset", "Variable"]
    ]

    return desc[cols]


D1_desc = descriptive_statistics(D1_clean, "D1_clean_for_modeling")
D2_desc = descriptive_statistics(D2_clean, "D2_external_clean_nonoverlapping")

descriptive_all = pd.concat([D1_desc, D2_desc], ignore_index=True)

D1_desc.to_csv(
    os.path.join(TABLE_DIR, "Descriptive_Statistics_D1_Clean.csv"),
    index=False
)

D2_desc.to_csv(
    os.path.join(TABLE_DIR, "Descriptive_Statistics_D2_External_Clean.csv"),
    index=False
)

descriptive_all.to_csv(
    os.path.join(TABLE_DIR, "Descriptive_Statistics_D1_D2_Clean.csv"),
    index=False
)


# ============================================================
# 10. KDE Kernel Density Plot
# No main heading inside figure.
# ============================================================

def plot_kde_descriptive(df, dataset_name, save_prefix):
    fig, axes = plt.subplots(3, 3, figsize=(16, 13))
    axes = axes.flatten()

    for i, col in enumerate(KDE_COLUMNS):
        ax = axes[i]
        values = df[col].dropna()

        if values.nunique() > 1:
            sns.kdeplot(
                x=values,
                fill=True,
                color=color_map[col],
                linewidth=2.0,
                alpha=0.40,
                ax=ax
            )
        else:
            ax.axvline(
                values.iloc[0],
                color=color_map[col],
                linewidth=2.0
            )

            ax.text(
                0.5,
                0.5,
                "Constant value",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=11
            )

        mean_val = values.mean()
        median_val = values.median()

        ax.axvline(
            mean_val,
            color="black",
            linestyle="--",
            linewidth=1.5,
            label="Mean"
        )

        ax.axvline(
            median_val,
            color="red",
            linestyle="-.",
            linewidth=1.5,
            label="Median"
        )

        stats_text = (
            f"n = {len(values)}\n"
            f"Mean = {mean_val:.2f}\n"
            f"Std = {values.std():.2f}\n"
            f"Min = {values.min():.2f}\n"
            f"Max = {values.max():.2f}"
        )

        ax.text(
            0.98,
            0.97,
            stats_text,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                edgecolor="gray",
                alpha=0.90
            )
        )

        if col == TARGET:
            title = "Compressive Strength"
            xlabel = "Compressive Strength (MPa)"
        else:
            title = col
            xlabel = f"{col} ({units[col]})"

        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.grid(False)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if i == 0:
            ax.legend(frameon=False, fontsize=10, loc="upper left")

    for j in range(len(KDE_COLUMNS), len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()

    png_path = os.path.join(FIGURE_DIR, f"{save_prefix}_KDE_Kernel_Distribution_No_Title.png")
    tiff_path = os.path.join(FIGURE_DIR, f"{save_prefix}_KDE_Kernel_Distribution_No_Title.tiff")
    pdf_path = os.path.join(FIGURE_DIR, f"{save_prefix}_KDE_Kernel_Distribution_No_Title.pdf")

    plt.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.savefig(tiff_path, dpi=600, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()

    print("Saved:", png_path)
    print("Saved:", tiff_path)
    print("Saved:", pdf_path)


# ============================================================
# 11. PCC Correlation Matrix Including Strength
# No title, no highlight, no output label.
# ============================================================

def plot_pcc_matrix(df, dataset_name, save_prefix):
    corr = df[PCC_COLUMNS].corr(method="pearson")

    corr.to_csv(
        os.path.join(TABLE_DIR, f"{save_prefix}_PCC_Matrix_Including_Strength.csv")
    )

    fig, ax = plt.subplots(figsize=(11.5, 9.5))

    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=1.0,
        linecolor="white",
        cbar_kws={
            "label": "Pearson correlation coefficient",
            "shrink": 0.82,
            "pad": 0.035
        },
        annot_kws={
            "fontsize": 10,
            "fontweight": "bold"
        },
        ax=ax
    )

    # No title inside plot.
    ax.set_title("")

    ax.set_xticklabels(
        ax.get_xticklabels(),
        rotation=40,
        ha="right",
        fontsize=11
    )

    ax.set_yticklabels(
        ax.get_yticklabels(),
        rotation=0,
        fontsize=11
    )

    ax.set_xlabel("")
    ax.set_ylabel("")

    plt.tight_layout()

    png_path = os.path.join(FIGURE_DIR, f"{save_prefix}_PCC_Matrix_Including_Strength_No_Title.png")
    tiff_path = os.path.join(FIGURE_DIR, f"{save_prefix}_PCC_Matrix_Including_Strength_No_Title.tiff")
    pdf_path = os.path.join(FIGURE_DIR, f"{save_prefix}_PCC_Matrix_Including_Strength_No_Title.pdf")

    plt.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.savefig(tiff_path, dpi=600, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()

    print("Saved:", png_path)
    print("Saved:", tiff_path)
    print("Saved:", pdf_path)


# ============================================================
# 12. VIF and TOL Calculation
# ============================================================

def calculate_vif_tol(df, features):
    X = df[features].copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())

    rows = []

    for feature in features:
        y_feature = X[feature].values
        X_other = X.drop(columns=[feature]).values

        model = LinearRegression()
        model.fit(X_other, y_feature)

        r2 = model.score(X_other, y_feature)

        if r2 >= 0.999999:
            vif = np.inf
            tol = 0.0
        else:
            vif = 1.0 / (1.0 - r2)
            tol = 1.0 / vif

        rows.append({
            "Feature": feature,
            "R2_with_other_features": r2,
            "VIF": vif,
            "TOL": tol
        })

    return pd.DataFrame(rows)


# ============================================================
# 13. Separate VIF + TOL Plot
# No main heading inside figure.
# ============================================================

def plot_vif_tol(df, dataset_name, save_prefix):
    vif_tol = calculate_vif_tol(df, FEATURES)

    vif_tol.to_csv(
        os.path.join(TABLE_DIR, f"{save_prefix}_VIF_TOL_Input_Features.csv"),
        index=False
    )

    y_pos = np.arange(len(FEATURES))

    vif_values = vif_tol["VIF"].values
    tol_values = vif_tol["TOL"].values

    max_vif = max(10.5, np.nanmax(vif_values) * 1.35)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8))
    ax_vif, ax_tol = axes

    colors = sns.color_palette("Set2", n_colors=len(FEATURES))

    # -----------------------------
    # VIF
    # -----------------------------
    ax_vif.barh(
        y_pos,
        vif_values,
        color=colors,
        edgecolor="black",
        linewidth=0.8
    )

    ax_vif.set_yticks(y_pos)
    ax_vif.set_yticklabels(FEATURES, fontsize=11)
    ax_vif.invert_yaxis()

    ax_vif.set_xlim(0, max_vif)
    ax_vif.set_xlabel("Variance Inflation Factor")
    ax_vif.set_title("VIF", fontsize=15, fontweight="bold")

    ax_vif.axvline(5, linestyle="--", linewidth=1.2, color="black")
    ax_vif.axvline(10, linestyle="-.", linewidth=1.2, color="black")

    for i, value in enumerate(vif_values):
        ax_vif.text(
            value + max_vif * 0.015,
            i,
            f"{value:.2f}",
            va="center",
            fontsize=10.5,
            fontweight="bold"
        )

    ax_vif.grid(False)
    ax_vif.spines["top"].set_visible(False)
    ax_vif.spines["right"].set_visible(False)

    # -----------------------------
    # TOL
    # -----------------------------
    ax_tol.barh(
        y_pos,
        tol_values,
        color=colors,
        edgecolor="black",
        linewidth=0.8
    )

    ax_tol.set_yticks(y_pos)
    ax_tol.set_yticklabels(FEATURES, fontsize=11)
    ax_tol.invert_yaxis()

    ax_tol.set_xlim(0, 1.05)
    ax_tol.set_xlabel("Tolerance")
    ax_tol.set_title("TOL", fontsize=15, fontweight="bold")

    ax_tol.axvline(0.10, linestyle="--", linewidth=1.2, color="black")
    ax_tol.axvline(0.20, linestyle="-.", linewidth=1.2, color="black")

    for i, value in enumerate(tol_values):
        label_x = min(value + 0.025, 1.00)

        ax_tol.text(
            label_x,
            i,
            f"{value:.2f}",
            va="center",
            fontsize=10.5,
            fontweight="bold"
        )

    ax_tol.grid(False)
    ax_tol.spines["top"].set_visible(False)
    ax_tol.spines["right"].set_visible(False)

    plt.subplots_adjust(wspace=0.42)
    plt.tight_layout()

    png_path = os.path.join(FIGURE_DIR, f"{save_prefix}_VIF_TOL_Diagnostics_No_Title.png")
    tiff_path = os.path.join(FIGURE_DIR, f"{save_prefix}_VIF_TOL_Diagnostics_No_Title.tiff")
    pdf_path = os.path.join(FIGURE_DIR, f"{save_prefix}_VIF_TOL_Diagnostics_No_Title.pdf")

    plt.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.savefig(tiff_path, dpi=600, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()

    print("Saved:", png_path)
    print("Saved:", tiff_path)
    print("Saved:", pdf_path)


# ============================================================
# 14. Generate Figures for D1 and D2
# ============================================================

for df_current, dataset_name, save_prefix in [
    (D1_clean, "D1 clean modeling dataset", "D1_Clean_Modeling_Data"),
    (D2_clean, "D2 external clean no-overlap dataset", "D2_External_Clean_No_Overlap")
]:

    plot_kde_descriptive(
        df=df_current,
        dataset_name=dataset_name,
        save_prefix=save_prefix
    )

    plot_pcc_matrix(
        df=df_current,
        dataset_name=dataset_name,
        save_prefix=save_prefix
    )

    plot_vif_tol(
        df=df_current,
        dataset_name=dataset_name,
        save_prefix=save_prefix
    )


# ============================================================
# 15. Final Dataset Preparation Summary
# ============================================================

dataset_summary = pd.DataFrame([
    {
        "Dataset": "D1",
        "Role": "Model development",
        "Raw_Rows": len(D1_raw),
        "Rows_After_IQR": len(D1_iqr),
        "Final_Clean_Rows": len(D1_clean),
        "Cleaning_Procedure": "IQR outlier removal + duplicate consolidation"
    },
    {
        "Dataset": "D2",
        "Role": "External validation",
        "Raw_Rows": len(D2_raw),
        "Rows_After_IQR": "Not applied",
        "Final_Clean_Rows": len(D2_clean),
        "Cleaning_Procedure": "Overlap removal with D1 + duplicate consolidation"
    }
])

dataset_summary.to_csv(
    os.path.join(TABLE_DIR, "Final_Dataset_Preparation_Summary.csv"),
    index=False
)

print("\n" + "=" * 100)
print("FINAL DATASET PREPARATION SUMMARY")
print("=" * 100)
print(dataset_summary)

print("\n" + "=" * 100)
print("PAPER STEP 1 COMPLETED")
print("=" * 100)
print("Results saved in:", OUTPUT_DIR)

print("\nClean datasets saved:")
print(os.path.join(DATA_DIR, "D1_clean_for_modeling.csv"))
print(os.path.join(DATA_DIR, "D2_external_clean_nonoverlapping.csv"))

print("\nMain paper figures without internal plot titles:")
print("1. D1_Clean_Modeling_Data_KDE_Kernel_Distribution_No_Title.png")
print("2. D1_Clean_Modeling_Data_PCC_Matrix_Including_Strength_No_Title.png")
print("3. D1_Clean_Modeling_Data_VIF_TOL_Diagnostics_No_Title.png")

print("\nSupplementary figures without internal plot titles:")
print("1. D2_External_Clean_No_Overlap_KDE_Kernel_Distribution_No_Title.png")
print("2. D2_External_Clean_No_Overlap_PCC_Matrix_Including_Strength_No_Title.png")
print("3. D2_External_Clean_No_Overlap_VIF_TOL_Diagnostics_No_Title.png")
