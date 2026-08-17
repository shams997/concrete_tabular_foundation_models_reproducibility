# =========================================================================================
# Pearson correlation network heatmap for cleaned model-development dataset
# Lower-triangle Pearson correlation heatmap + feature-target network arcs
# No VIF / no rose diagram
# =========================================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import matplotlib
from scipy.stats import pearsonr

# =========================================================================================
# 1. Environment and font settings
# =========================================================================================

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"]
plt.rcParams["axes.unicode_minus"] = False

# =========================================================================================
# 2. Input and output paths
# =========================================================================================

DATA_PATH = r"results/01_data_preparation/Clean_Datasets/D1_clean_for_modeling.csv"

OUTPUT_DIR = r"results/01_data_preparation/Pearson_Correlation_Network_Heatmap"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================================================
# 3. Variables used in the manuscript
# =========================================================================================

features_list = [
    "Cement",
    "BFS",
    "Fly ash",
    "Water",
    "Superplasticizer",
    "Coarse aggregate",
    "Fine aggregate",
    "Age"
]

target_var = "Strength"

# =========================================================================================
# 4. Color settings
# =========================================================================================

scheme = {
    "heatmap_cmap": "RdBu_r",
    "node_color": "#333333",
    "net_pos": "#d62728",     # red = positive target correlation
    "net_neg": "#1f77b4"      # blue = negative target correlation
}

# =========================================================================================
# 5. Drawing function
# =========================================================================================

def draw_correlation_network_heatmap(
    features,
    feature_corr,
    target_name,
    target_corr,
    target_p,
    output_dir,
    output_filename="Figure_Pearson_Correlation_Network_Heatmap"
):
    n = len(features)

    fig, ax = plt.subplots(figsize=(13.5, 8.8), facecolor="white")

    cmap_heat = plt.get_cmap(scheme["heatmap_cmap"])
    norm = mcolors.Normalize(vmin=-1, vmax=1)

    color_pos = scheme["net_pos"]
    color_neg = scheme["net_neg"]

    # =====================================================================================
    # Draw lower-triangle Pearson correlation heatmap
    # =====================================================================================

    for i in range(n):
        for j in range(n):
            if i >= j:
                val = feature_corr[i, j]
                color = cmap_heat(norm(val))

                rect_x = j
                rect_y = n - 1 - i

                rect = patches.Rectangle(
                    (rect_x, rect_y),
                    1,
                    1,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=1.0
                )
                ax.add_patch(rect)

                rgb = color[:3]
                brightness = sum(rgb) / 3

                if i == j:
                    text_color = "white"
                    font_weight = "bold"
                else:
                    text_color = "black" if brightness > 0.55 else "white"
                    if abs(val) < 0.40:
                        text_color = "black"
                    font_weight = "bold"

                ax.text(
                    rect_x + 0.5,
                    rect_y + 0.5,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                    color=text_color
                )

    # =====================================================================================
    # Draw target node and feature-target correlation arcs
    # =====================================================================================

    target_x = n * 0.88
    target_y = n - 1.90

    ax.scatter(
        target_x,
        target_y,
        s=320,
        c=scheme["node_color"],
        zorder=10,
        edgecolors="white",
        linewidths=1.5
    )

    ax.text(
        target_x + 0.50,
        target_y,
        target_name,
        ha="left",
        va="center",
        fontsize=20,
        fontweight="bold",
        color="black"
    )

    for i in range(n):
        corr_val = target_corr[i]
        p_val = target_p[i]

        line_color = color_pos if corr_val > 0 else color_neg
        line_width = 0.8 + abs(corr_val) ** 1.5 * 6.0
        line_style = "-" if p_val < 0.05 else "--"

        start_x = i + 0.5
        start_y = n - 1 - i + 1.0

        end_x = target_x
        end_y = target_y

        if i < n / 2:
            rad = -0.18 - (n / 2 - i) * 0.025
        else:
            rad = 0.12 + (i - n / 2) * 0.025

        con = patches.ConnectionPatch(
            xyA=(start_x, start_y),
            xyB=(end_x, end_y),
            coordsA="data",
            coordsB="data",
            axesA=ax,
            axesB=ax,
            arrowstyle="-",
            connectionstyle=f"arc3,rad={rad}",
            color=line_color,
            linewidth=line_width,
            linestyle=line_style,
            alpha=0.95,
            zorder=5
        )

        ax.add_patch(con)

    # =====================================================================================
    # Axis settings
    # =====================================================================================

    ax.set_xlim(0, n + 3.6)
    ax.set_ylim(-0.72, n + 2.2)

    ax.set_xticks(np.arange(n) + 0.5)
    ax.set_xticklabels(
        features,
        rotation=45,
        ha="right",
        rotation_mode="anchor",
        fontsize=11,
        fontweight="bold"
    )

    ax.set_yticks(np.arange(n) + 0.5)
    ax.set_yticklabels(
        features[::-1],
        fontsize=12,
        fontweight="bold"
    )

    # Make x and y labels close to the heatmap, like the reference plot
    ax.tick_params(axis="x", length=0, pad=-3)
    ax.tick_params(axis="y", length=0, pad=1)

    for spine in ax.spines.values():
        spine.set_visible(False)

    # Heading intentionally removed.

    # =====================================================================================
    # Colorbar
    # =====================================================================================

    # Colorbar moved upward and kept separate from x-axis labels
    cbar_ax = ax.inset_axes([0.04, -0.155, 0.42, 0.035])

    cb = plt.colorbar(
        cm.ScalarMappable(norm=norm, cmap=cmap_heat),
        cax=cbar_ax,
        orientation="horizontal"
    )

    cb.set_label(
        "Pearson correlation coefficient",
        fontsize=12,
        fontweight="bold",
        labelpad=1
    )
    cb.ax.tick_params(labelsize=10, pad=1)

    # =====================================================================================
    # Legends placed on the right side
    # =====================================================================================

    # Target correlation legend
    legend_color_elements = [
        matplotlib.lines.Line2D(
            [0], [0],
            color=color_pos,
            lw=3.0,
            label="Positive"
        ),
        matplotlib.lines.Line2D(
            [0], [0],
            color=color_neg,
            lw=3.0,
            label="Negative"
        )
    ]

    legend_color = ax.legend(
        handles=legend_color_elements,
        title="Target correlation",
        loc="upper left",
        bbox_to_anchor=(0.82, 0.61),
        frameon=True,
        fontsize=10,
        title_fontsize=11
    )
    ax.add_artist(legend_color)

    # Significance legend
    sig_handles = [
        matplotlib.lines.Line2D(
            [0], [0],
            color="gray",
            lw=2.5,
            linestyle="-",
            label=r"$p<0.05$"
        ),
        matplotlib.lines.Line2D(
            [0], [0],
            color="gray",
            lw=2.5,
            linestyle="--",
            label=r"$p\geq0.05$"
        )
    ]

    legend_sig = ax.legend(
        handles=sig_handles,
        title="Significance",
        loc="upper left",
        bbox_to_anchor=(0.82, 0.43),
        frameon=True,
        fontsize=10,
        title_fontsize=11
    )
    ax.add_artist(legend_sig)

    # Strength legend
    width_handles = [
        matplotlib.lines.Line2D(
            [0], [0],
            color="gray",
            lw=0.8 + 0.3 ** 1.5 * 6.0,
            label=r"$|r|=0.3$"
        ),
        matplotlib.lines.Line2D(
            [0], [0],
            color="gray",
            lw=0.8 + 0.5 ** 1.5 * 6.0,
            label=r"$|r|=0.5$"
        ),
        matplotlib.lines.Line2D(
            [0], [0],
            color="gray",
            lw=0.8 + 0.8 ** 1.5 * 6.0,
            label=r"$|r|=0.8$"
        )
    ]

    legend_width = ax.legend(
        handles=width_handles,
        title="Strength",
        loc="upper left",
        bbox_to_anchor=(0.82, 0.27),
        frameon=True,
        fontsize=10,
        title_fontsize=11
    )
    ax.add_artist(legend_width)

    # =====================================================================================
    # Save figure
    # =====================================================================================

    plt.subplots_adjust(
        left=0.115,
        right=0.97,
        top=0.96,
        bottom=0.13
    )

    png_path = os.path.join(output_dir, f"{output_filename}.png")
    tiff_path = os.path.join(output_dir, f"{output_filename}.tiff")
    pdf_path = os.path.join(output_dir, f"{output_filename}.pdf")

    plt.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.savefig(tiff_path, dpi=600, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")

    plt.close()

    print("Saved Pearson correlation network heatmap:")
    print(png_path)
    print(tiff_path)
    print(pdf_path)

# =========================================================================================
# 6. Data analysis and execution
# =========================================================================================

df = pd.read_csv(DATA_PATH)

required_cols = features_list + [target_var]
df = df[required_cols].copy()

for col in required_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=required_cols)

# Feature-feature Pearson correlation matrix
feature_corr = df[features_list].corr(method="pearson").values

# Feature-target Pearson correlation and p-values
target_corr = []
target_p = []

for feat in features_list:
    r, p = pearsonr(df[feat], df[target_var])
    target_corr.append(r)
    target_p.append(p)

target_corr = np.array(target_corr)
target_p = np.array(target_p)

draw_correlation_network_heatmap(
    features=features_list,
    feature_corr=feature_corr,
    target_name=target_var,
    target_corr=target_corr,
    target_p=target_p,
    output_dir=OUTPUT_DIR,
    output_filename="Figure_Pearson_Correlation_Network_Heatmap_Model_Development"
)