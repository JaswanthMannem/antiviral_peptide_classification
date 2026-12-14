import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from src.config import load_config

st.set_page_config(
    page_title="AVP Identification — Reproducibility & Optimization Dashboard",
    page_icon="🧬",
    layout="wide",
)

CFG = load_config()
BASE_DIR = CFG["paths"]["baseline_results_dir"]
OPT_DIR = CFG["paths"]["optimized_results_dir"]
PPT_DIR = CFG["paths"]["presentation_dir"]

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


@st.cache_data
def load_all_results():
    baselines = {}
    for enc in ["AAC", "PAAC", "QSO", "Merged"]:
        path = BASE_DIR / f"baseline_{enc}.csv"
        if path.exists():
            baselines[enc] = pd.read_csv(path)

    opt_res = pd.read_csv(OPT_DIR / "optimized_results.csv")
    hom_res = pd.read_csv(OPT_DIR / "homology_leakage_audit.csv")
    shap_rank = pd.read_csv(OPT_DIR / "shap_feature_ranking.csv", index_col=0)
    opt_params = pd.read_csv(OPT_DIR / "optuna_best_lgbm_params.csv", index_col=0)
    base_folds = pd.read_csv(BASE_DIR / "cv_folds_Merged.csv")
    opt_folds = pd.read_csv(OPT_DIR / "cv_folds_optimized.csv")
    return baselines, opt_res, hom_res, shap_rank, opt_params, base_folds, opt_folds


baselines, opt_res, hom_res, shap_rank, opt_params, base_folds, opt_folds = load_all_results()

# --- Header ---
st.title("🧬 Antiviral Peptide (AVP) Identification: Benchmark & Optimization")
st.caption(
    "Reproducing & Extending Ahamed et al. (IEEE/ACM TCBB, 2026) | "
    "Biophysical Feature Augmentation + SHAP Pruning + Regularized Boosting Ensemble"
)

# --- Top KPI Strip ---
base_lgbm = baselines["Merged"].loc[baselines["Merged"]["Model"] == "LGBM"].iloc[0]
ens_orig = opt_res[
    (opt_res["Model"] == "Hybrid_Boosting_Ensemble")
    & (opt_res["Test_Split"] == "Original_90pct_Test")
].iloc[0]
lgbm_opt_orig = opt_res[
    (opt_res["Model"] == "Optuna_Reg_LGBM")
    & (opt_res["Test_Split"] == "Original_90pct_Test")
].iloc[0]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "Test Accuracy (Ensemble)",
    f"{ens_orig['Accuracy']*100:.2f}%",
    f"+{(ens_orig['Accuracy'] - base_lgbm['Accuracy'])*100:.2f}% vs Baseline",
)
k2.metric(
    "Matthews Corr. Coeff (MCC)",
    f"{ens_orig['MCC']:.4f}",
    f"+{ens_orig['MCC'] - base_lgbm['MCC']:.4f} vs Baseline",
)
k3.metric(
    "ROC-AUC",
    f"{ens_orig['ROC_AUC']:.4f}",
    f"+{ens_orig['ROC_AUC'] - base_lgbm['ROC_AUC']:.4f} vs Baseline",
)
k4.metric(
    "F1 Score",
    f"{ens_orig['F1']:.4f}",
    f"+{ens_orig['F1'] - base_lgbm['F1']:.4f} vs Baseline",
)
k5.metric(
    "Optuna LGBM Runtime",
    f"{lgbm_opt_orig['Time_s']:.2f}s",
    f"{lgbm_opt_orig['Time_s'] - base_lgbm['Time_s']:.2f}s (34% faster)",
)

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Baseline vs. Optimized",
    "🔬 Baseline Reproduction (11 Models)",
    "🛡️ Homology Leakage Audit",
    "🧠 SHAP & Hyperparameters",
    "🧪 Sequence Biophysical Profiler",
])

# === TAB 1: Baseline vs Optimized ===
with tab1:
    st.subheader("Independent Test Set Comparison (N = 7,909 Peptides)")

    comp_rows = [
        {
            "Pipeline": "Paper Baseline LGBM (86D)",
            "Accuracy": base_lgbm["Accuracy"],
            "F1": base_lgbm["F1"],
            "ROC_AUC": base_lgbm["ROC_AUC"],
            "MCC": base_lgbm["MCC"],
        },
        {
            "Pipeline": "Optuna Reg-LGBM (Bio+SHAP, 75D)",
            "Accuracy": lgbm_opt_orig["Accuracy"],
            "F1": lgbm_opt_orig["F1"],
            "ROC_AUC": lgbm_opt_orig["ROC_AUC"],
            "MCC": lgbm_opt_orig["MCC"],
        },
        {
            "Pipeline": "Hybrid Ensemble: LGBM+Cat+XGB (75D)",
            "Accuracy": ens_orig["Accuracy"],
            "F1": ens_orig["F1"],
            "ROC_AUC": ens_orig["ROC_AUC"],
            "MCC": ens_orig["MCC"],
        },
    ]
    comp_df = pd.DataFrame(comp_rows)
    melted = comp_df.melt(id_vars="Pipeline", var_name="Metric", value_name="Score")

    fig_bar = px.bar(
        melted,
        x="Metric",
        y="Score",
        color="Pipeline",
        barmode="group",
        text_auto=".4f",
        range_y=[0.78, 1.01],
        color_discrete_sequence=["#6c757d", "#2a9d8f", "#1d3557"],
    )
    fig_bar.update_layout(height=430, legend_title_text="Model Pipeline")
    st.plotly_chart(fig_bar, use_container_width=True)

    c_left, c_right = st.columns([1.2, 1])
    with c_left:
        st.markdown("#### Full Optimized Metrics Table (Original vs. Strict Non-Homologous)")
        st.dataframe(opt_res, use_container_width=True, hide_index=True)

    with c_right:
        st.markdown("#### 10-Fold CV Fold-by-Fold Accuracy Trajectory")
        fold_df = pd.DataFrame({
            "Fold": [f"Fold {i+1}" for i in range(len(base_folds))],
            "Paper Baseline LGBM": base_folds["LGBM"].values,
            "Optuna Reg-LGBM": opt_folds["Optuna_Reg_LGBM"].values,
            "Hybrid Ensemble": opt_folds["Hybrid_Boosting_Ensemble"].values,
        })
        fig_folds = px.line(
            fold_df.melt(id_vars="Fold", var_name="Model", value_name="CV Accuracy"),
            x="Fold",
            y="CV Accuracy",
            color="Model",
            markers=True,
            range_y=[0.89, 0.985],
        )
        fig_folds.update_layout(height=320)
        st.plotly_chart(fig_folds, use_container_width=True)
        st.info("Paired 10-Fold CV t-test vs. Paper LGBM: **t = 26.5843, p = 7.29e-10** (Hybrid Ensemble)")

# === TAB 2: Baseline Reproduction ===
with tab2:
    st.subheader("Reproduced Baseline Across All 11 Classifiers & 4 Encodings")
    enc_choice = st.selectbox(
        "Select Feature Representation:",
        ["Merged", "PAAC", "AAC", "QSO"],
        format_func=lambda x: {
            "AAC": "AAC — Amino Acid Composition (20D)",
            "PAAC": "PAAC — Pseudo-Amino Acid Composition (22D)",
            "QSO": "QSO — Quasi-Sequence-Order (44D)",
            "Merged": "Merged — AAC + PAAC + QSO (86D)",
        }[x],
    )

    df_enc = baselines[enc_choice].sort_values("MCC", ascending=False)
    st.dataframe(df_enc, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        fig_scatter = px.scatter(
            df_enc,
            x="Time_s",
            y="MCC",
            text="Model",
            size="Accuracy",
            color="ROC_AUC",
            log_x=True,
            title=f"Accuracy (MCC) vs. Runtime Trade-off ({enc_choice})",
            labels={"Time_s": "10-Fold CV + Test Time (s, log scale)", "MCC": "Test MCC"},
        )
        fig_scatter.update_traces(textposition="top center")
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col_b:
        roc_img = BASE_DIR / f"roc_{enc_choice}.png"
        if roc_img.exists():
            st.image(str(roc_img), caption=f"ROC Curves Across 11 Classifiers ({enc_choice})", use_container_width=True)

# === TAB 3: Homology Leakage Audit ===
with tab3:
    st.subheader("Addressing Section III-I: 90% CD-HIT vs. Strict Non-Homologous Generalization")
    st.markdown(
        "Filtering out test sequences sharing **> 0.25 3-mer Jaccard similarity** (~45–50% sequence identity) "
        "with any training peptide removes **2,424 near-homologs**, leaving **5,485 strictly non-homologous test sequences**."
    )

    hom_compare = pd.DataFrame([
        {
            "Model": "Paper Baseline LGBM (86D)",
            "Original Test (N=7,909) Acc": 0.9214,
            "Strict Non-Homologous (N=5,485) Acc": 0.9189,
            "Original Test MCC": 0.8435,
            "Strict Non-Homologous MCC": 0.8396,
        },
        {
            "Model": "Optuna Reg-LGBM (75D)",
            "Original Test (N=7,909) Acc": 0.9690,
            "Strict Non-Homologous (N=5,485) Acc": 0.9648,
            "Original Test MCC": 0.9386,
            "Strict Non-Homologous MCC": 0.9305,
        },
        {
            "Model": "Hybrid Ensemble (75D)",
            "Original Test (N=7,909) Acc": 0.9691,
            "Strict Non-Homologous (N=5,485) Acc": 0.9648,
            "Original Test MCC": 0.9391,
            "Strict Non-Homologous MCC": 0.9309,
        },
    ])
    st.dataframe(hom_compare, use_container_width=True, hide_index=True)

    prog_img = PPT_DIR / "feature_progression_curve.png"
    if prog_img.exists():
        st.image(str(prog_img), caption="Progressive Gain Across Feature Representations", use_container_width=True)

# === TAB 4: SHAP & Hyperparameters ===
with tab4:
    st.subheader("Model Explainability (SHAP) & Bayesian Hyperparameter Tuning")
    left_s, right_s = st.columns([1.3, 1])

    with left_s:
        shap_img = PPT_DIR / "shap_optimized_beeswarm.png"
        if shap_img.exists():
            st.image(str(shap_img), caption="Top 15 Features by TreeSHAP Impact (101D -> 75D Selected)", use_container_width=True)

    with right_s:
        top_n = st.slider("Top N Features by Mean |SHAP|:", min_value=10, max_value=75, value=20)
        top_df = shap_rank.head(top_n).reset_index()
        top_df.columns = ["Feature", "Mean_Abs_SHAP"]
        top_df["Type"] = top_df["Feature"].apply(
            lambda f: "Biophysical (Engineered)" if f.startswith("bio_") else "Sequence Encoding (iLearnPlus)"
        )
        fig_shap = px.bar(
            top_df.iloc[::-1],
            x="Mean_Abs_SHAP",
            y="Feature",
            color="Type",
            orientation="h",
            title=f"Top {top_n} Ranked Features",
            color_discrete_map={
                "Biophysical (Engineered)": "#e76f51",
                "Sequence Encoding (iLearnPlus)": "#457b9d",
            },
        )
        fig_shap.update_layout(height=480)
        st.plotly_chart(fig_shap, use_container_width=True)

    st.markdown("#### Optuna Bayesian Best Hyperparameters (Regularized LightGBM)")
    st.dataframe(opt_params.T, use_container_width=True, hide_index=True)

# === TAB 5: Live Sequence Biophysical Profiler ===
with tab5:
    st.subheader("Interactive Peptide Biophysical Descriptor Inspector")
    sample_seq = st.text_input(
        "Enter an amino acid sequence (20 standard residues):",
        value="GIGKFLHSAKKFGKAFVGEIMNS",
    ).strip().upper()

    clean_seq = "".join(ch for ch in sample_seq if ch in VALID_AA)
    if len(clean_seq) < 2:
        st.warning("Please enter at least 2 valid standard amino acid characters (A–Y).")
    else:
        pa = ProteinAnalysis(clean_seq)
        length = len(clean_seq)
        helix, turn, sheet = pa.secondary_structure_fraction()
        cat_frac = sum(clean_seq.count(aa) for aa in "KRH") / length
        ani_frac = sum(clean_seq.count(aa) for aa in "DE") / length
        hyd_frac = sum(clean_seq.count(aa) for aa in "AVILMFYW") / length

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Length / Mol. Weight", f"{length} aa / {pa.molecular_weight():.1f} Da")
        m2.metric("Net Charge (pH 7.4)", f"{pa.charge_at_pH(7.4):+.2f}", f"pI = {pa.isoelectric_point():.2f}")
        m3.metric("GRAVY Hydrophobicity", f"{pa.gravy():.3f}", f"Aromaticity = {pa.aromaticity():.3f}")
        m4.metric("Cationic / Hydrophobic", f"{cat_frac*100:.1f}% / {hyd_frac*100:.1f}%", f"Instability = {pa.instability_index():.1f}")

        aa_counts = pd.DataFrame({
            "Amino Acid": list("ACDEFGHIKLMNPQRSTVWY"),
            "Fraction": [clean_seq.count(aa) / length for aa in "ACDEFGHIKLMNPQRSTVWY"],
        })
        fig_aa = px.bar(aa_counts, x="Amino Acid", y="Fraction", title="Residue Composition Profile (AAC)")
        st.plotly_chart(fig_aa, use_container_width=True)