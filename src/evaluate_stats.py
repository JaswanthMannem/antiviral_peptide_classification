import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import load_config

CFG = load_config()
BASE_DIR = CFG["paths"]["baseline_results_dir"]
OPT_DIR = CFG["paths"]["optimized_results_dir"]
PPT_DIR = CFG["paths"]["presentation_dir"]

sns.set_theme(style="whitegrid", font_scale=1.05)


def plot_baseline_vs_optimized():
    base_merged = pd.read_csv(BASE_DIR / "baseline_Merged.csv")
    base_lgbm = base_merged[base_merged["Model"] == "LGBM"].iloc[0]

    opt_df = pd.read_csv(OPT_DIR / "optimized_results.csv")
    opt_orig = opt_df[opt_df["Test_Split"] == "Original_90pct_Test"]

    records = [
        {
            "Variant": "Paper Baseline\n(LGBM, 86D)",
            "Accuracy": base_lgbm["Accuracy"],
            "F1 Score": base_lgbm["F1"],
            "ROC-AUC": base_lgbm["ROC_AUC"],
            "MCC": base_lgbm["MCC"],
        }
    ]
    for _, row in opt_orig.iterrows():
        label = "Optuna Reg-LGBM\n(Bio+SHAP, 75D)" if "LGBM" in row["Model"] else "Hybrid Ensemble\n(LGBM+Cat+XGB)"
        records.append({
            "Variant": label,
            "Accuracy": row["Accuracy"],
            "F1 Score": row["F1"],
            "ROC-AUC": row["ROC_AUC"],
            "MCC": row["MCC"],
        })

    comp_df = pd.DataFrame(records).melt(id_vars="Variant", var_name="Metric", value_name="Score")

    plt.figure(figsize=(10, 5.5))
    ax = sns.barplot(data=comp_df, x="Metric", y="Score", hue="Variant", palette="viridis")
    plt.ylim(0.75, 1.02)
    plt.title("Independent Test Performance: Paper Baseline vs. Optimized Pipeline")
    plt.ylabel("Score")
    plt.xlabel("")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f", fontsize=8, padding=2)
    plt.legend(title="Model Pipeline", loc="lower right")
    plt.tight_layout()
    plt.savefig(PPT_DIR / "comparison_baseline_vs_optimized.png", dpi=300)
    plt.close()


def plot_runtime_comparison():
    base_merged = pd.read_csv(BASE_DIR / "baseline_Merged.csv").sort_values("Time_s")
    plt.figure(figsize=(10, 5))
    colors = ["#2a9d8f" if m == "LGBM" else "#8d99ae" for m in base_merged["Model"]]
    bars = plt.bar(base_merged["Model"], base_merged["Time_s"], color=colors)
    plt.yscale("log")
    plt.ylabel("Execution Time (seconds, log scale)")
    plt.title("Computational Efficiency Across Classifiers (10-Fold CV + Test on Merged Set)")
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, h * 1.12, f"{h:.1f}s", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(PPT_DIR / "runtime_comparison_log.png", dpi=300)
    plt.close()


def plot_feature_encoding_progression():
    rows = []
    for enc in ["AAC", "PAAC", "QSO", "Merged"]:
        df = pd.read_csv(BASE_DIR / f"baseline_{enc}.csv")
        lgbm = df[df["Model"] == "LGBM"].iloc[0]
        rows.append({"Encoding": enc, "Accuracy": lgbm["Accuracy"], "F1": lgbm["F1"], "MCC": lgbm["MCC"]})

    opt_df = pd.read_csv(OPT_DIR / "optimized_results.csv")
    ens = opt_df[(opt_df["Model"] == "Hybrid_Boosting_Ensemble") & (opt_df["Test_Split"] == "Original_90pct_Test")].iloc[0]
    rows.append({"Encoding": "Merged + Bio\n(Optimized)", "Accuracy": ens["Accuracy"], "F1": ens["F1"], "MCC": ens["MCC"]})

    prog_df = pd.DataFrame(rows).melt(id_vars="Encoding", var_name="Metric", value_name="Score")
    plt.figure(figsize=(9.5, 5))
    ax = sns.lineplot(data=prog_df, x="Encoding", y="Score", hue="Metric", marker="o", linewidth=2.5, markersize=8)
    plt.ylim(0.78, 0.96)
    plt.title("Progressive Gain Across Feature Representations (LightGBM -> Optimized Ensemble)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(PPT_DIR / "feature_progression_curve.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    plot_baseline_vs_optimized()
    plot_runtime_comparison()
    plot_feature_encoding_progression()
    print("Saved all presentation charts to:", PPT_DIR)