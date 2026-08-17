"""Collect generated vector PDFs into manuscript-style figure names.

Figure 1 (workflow) is intentionally not generated here because it is manually created in PowerPoint.
Run this after the analysis scripts have generated their figures.
"""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "manuscript"
OUT.mkdir(parents=True, exist_ok=True)

# Relative source paths. If a plotting script changes a long internal filename, update only this mapping.
MAPPING = {
    # Fig. 1: manual workflow PDF should be placed by the authors as fig_01_workflow.pdf
    "fig_02_kde_distribution.pdf": ROOT / "results/01_data_preparation/Figures/D1_Clean_Modeling_Data_KDE_Kernel_Distribution_No_Title.pdf",
    "fig_03_pearson_correlation_network.pdf": ROOT / "results/01_data_preparation/Pearson_Correlation_Network_Heatmap/Figure_Pearson_Correlation_Network_Heatmap_Model_Development.pdf",
    "fig_04_vif_tolerance.pdf": ROOT / "results/01_data_preparation/Figures/D1_Clean_Modeling_Data_VIF_TOL_Diagnostics_No_Title.pdf",
    "fig_05_internal_prediction_3x2.pdf": ROOT / "results/02_internal_validation/Figures_Combined_Prediction/Figure_Combined_Test_Only_Prediction_Plots_3x2.pdf",
    "fig_06_repeated_split_metrics.pdf": ROOT / "results/02_internal_validation/Figures_Bar_Comparison/Figure_Bar_30_Repeated_Splits_R2_RMSE_MAE.pdf",
    "fig_07_external_prediction_tabpfn_tabicl.pdf": ROOT / "results/03_external_validation/Figures/fig_08_external_prediction_tabpfn_tabicl.pdf",
    "fig_08_external_metric_comparison.pdf": ROOT / "results/03_external_validation/Figures/fig_09_external_metric_comparison.pdf",
    "fig_09_shap_global_importance.pdf": ROOT / "results/04_explainability/Figures/Figure_4A_TabPFN_Kernel_SHAP_Global_Importance_Full_External_No_Title.pdf",
    "fig_10_shap_summary.pdf": ROOT / "results/04_explainability/Figures/Figure_4B_TabPFN_Kernel_SHAP_Beeswarm_Full_External_No_Title.pdf",
    "fig_11_pdp_ice.pdf": ROOT / "results/04_explainability/Figures/Figure_4C_TabPFN_Combined_PDP_ICE_Top4_Full_External_No_Title.pdf",
    "fig_12_permutation_importance.pdf": ROOT / "results/04_explainability/Figures/Figure_4F_TabPFN_Permutation_Importance_Full_External_No_Title.pdf",
}

for dest_name, src in MAPPING.items():
    if src.exists():
        shutil.copy2(src, OUT / dest_name)
        print(f"Copied: {dest_name}")
    else:
        print(f"Missing (run the corresponding stage first): {src}")
