import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna
import shap

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    cohen_kappa_score
)
from sklearn.ensemble import VotingClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import ttest_rel

from src.config import load_config
from src.features import build_augmented_datasets
from src.homology_split import filter_non_homologous_test

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

CFG = load_config()
BASE_DIR = CFG["paths"]["baseline_results_dir"]
OPT_DIR = CFG["paths"]["optimized_results_dir"]
PPT_DIR = CFG["paths"]["presentation_dir"]


def select_top_features_shap(X_train: pd.DataFrame, y_train: np.ndarray, top_k: int = 75) -> list[str]:
    """Rank all 101 features using mean |SHAP| and prune noisy dimensions."""
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)

    probe = LGBMClassifier(
        n_estimators=200, learning_rate=0.08, num_leaves=45,
        max_depth=6, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.5, reg_lambda=1.0, random_state=42, verbose=-1, n_jobs=-1
    )
    probe.fit(X_res, y_res)

    explainer = shap.TreeExplainer(probe)
    shap_vals = explainer.shap_values(X_train.iloc[:3000])
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    ranking = pd.Series(mean_abs_shap, index=X_train.columns).sort_values(ascending=False)
    ranking.to_csv(OPT_DIR / "shap_feature_ranking.csv", header=["mean_abs_shap"])

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, X_train.iloc[:3000], max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(PPT_DIR / "shap_optimized_beeswarm.png", dpi=300, bbox_inches="tight")
    plt.close()

    selected = list(ranking.index[:top_k])
    print(f"SHAP Feature Selection: kept top {len(selected)} / {X_train.shape[1]} features")
    return selected


def tune_lgbm_optuna(X_train: pd.DataFrame, y_train: np.ndarray, n_trials: int = 20) -> dict:
    """Bayesian hyperparameter search fixing the paper's unpruned num_leaves=127 setting."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def objective(trial):
        max_depth = trial.suggest_int("max_depth", 5, 8)
        max_possible_leaves = min(96, (2 ** max_depth) - 4)
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 450),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
            "max_depth": max_depth,
            "num_leaves": trial.suggest_int("num_leaves", 16, max_possible_leaves),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 60),
            "subsample": trial.suggest_float("subsample", 0.7, 0.95),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "random_state": 42,
            "verbose": -1,
            "n_jobs": -1,
        }
        mccs = []
        for tr_idx, va_idx in skf.split(X_train, y_train):
            pipe = ImbPipeline([("smote", SMOTE(random_state=42)), ("clf", LGBMClassifier(**params))])
            pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            pred = pipe.predict(X_train.iloc[va_idx])
            mccs.append(matthews_corrcoef(y_train[va_idx], pred))
        return float(np.mean(mccs))

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    best = study.best_params
    best.update({"subsample_freq": 1, "random_state": 42, "verbose": -1, "n_jobs": -1})
    pd.Series(best).to_csv(OPT_DIR / "optuna_best_lgbm_params.csv")
    print(f"Optuna Best 5-Fold MCC: {study.best_value:.4f} | Params: {best}")
    return best


def run_optimization_pipeline():
    X_tr_aug, y_tr, X_te_aug, y_te, train_seqs, test_seqs = build_augmented_datasets()
    strict_mask = filter_non_homologous_test(train_seqs, test_seqs, max_jaccard=0.25)

    # 1. SHAP-based feature pruning (101 -> 75 features)
    selected_cols = select_top_features_shap(X_tr_aug, y_tr, top_k=75)
    X_tr_sel = X_tr_aug[selected_cols]
    X_te_sel = X_te_aug[selected_cols]

    # 2. Optuna Bayesian tuning for regularized LightGBM
    best_lgbm_params = tune_lgbm_optuna(X_tr_sel, y_tr, n_trials=20)

    # 3. Regularized LGBM + Heterogeneous Soft-Voting Ensemble (LGBM + CatBoost + XGBoost)
    opt_lgbm = LGBMClassifier(**best_lgbm_params)
    opt_cat = CatBoostClassifier(
        iterations=400, learning_rate=0.07, depth=6,
        l2_leaf_reg=3.0, random_seed=42, verbose=0, thread_count=-1
    )
    opt_xgb = XGBClassifier(
        n_estimators=350, learning_rate=0.06, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5,
        reg_lambda=2.0, random_state=42, eval_metric="logloss", n_jobs=-1
    )

    ensemble = VotingClassifier(
        estimators=[("lgbm", opt_lgbm), ("cat", opt_cat), ("xgb", opt_xgb)],
        voting="soft",
        weights=[2, 2, 1],
        n_jobs=-1
    )

    candidates = {
        "Optuna_Reg_LGBM": opt_lgbm,
        "Hybrid_Boosting_Ensemble": ensemble,
    }

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    summary_rows = []
    opt_fold_accs = {}

    for name, model in candidates.items():
        t0 = time.perf_counter()
        cv_accs = []
        for tr_idx, va_idx in skf.split(X_tr_sel, y_tr):
            pipe = ImbPipeline([("smote", SMOTE(random_state=42)), ("clf", model)])
            pipe.fit(X_tr_sel.iloc[tr_idx], y_tr[tr_idx])
            cv_accs.append(accuracy_score(y_tr[va_idx], pipe.predict(X_tr_sel.iloc[va_idx])))
        opt_fold_accs[name] = cv_accs

        full_pipe = ImbPipeline([("smote", SMOTE(random_state=42)), ("clf", model)])
        full_pipe.fit(X_tr_sel, y_tr)
        elapsed = time.perf_counter() - t0

        for split_label, mask in [("Original_90pct_Test", np.ones(len(y_te), dtype=bool)), ("Strict_NonHomologous_Test", strict_mask)]:
            y_pred = full_pipe.predict(X_te_sel.iloc[mask])
            y_prob = full_pipe.predict_proba(X_te_sel.iloc[mask])[:, 1]
            summary_rows.append({
                "Model": name,
                "Test_Split": split_label,
                "CV_Acc_10Fold": round(np.mean(cv_accs), 4),
                "Accuracy": round(accuracy_score(y_te[mask], y_pred), 4),
                "Precision": round(precision_score(y_te[mask], y_pred), 4),
                "Recall": round(recall_score(y_te[mask], y_pred), 4),
                "F1": round(f1_score(y_te[mask], y_pred), 4),
                "ROC_AUC": round(roc_auc_score(y_te[mask], y_prob), 4),
                "PR_AUC": round(average_precision_score(y_te[mask], y_prob), 4),
                "MCC": round(matthews_corrcoef(y_te[mask], y_pred), 4),
                "Kappa": round(cohen_kappa_score(y_te[mask], y_pred), 4),
                "Time_s": round(elapsed, 2),
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OPT_DIR / "optimized_results.csv", index=False)
    pd.DataFrame(opt_fold_accs).to_csv(OPT_DIR / "cv_folds_optimized.csv", index=False)

    print("\n" + "=" * 75)
    print("OPTIMIZED MODEL RESULTS (Original vs. Strict Non-Homologous Test)")
    print("=" * 75)
    print(summary_df.to_string(index=False))

    base_folds_path = BASE_DIR / "cv_folds_Merged.csv"
    if base_folds_path.exists():
        base_folds = pd.read_csv(base_folds_path)["LGBM"].values
        for name, folds in opt_fold_accs.items():
            t_stat, p_val = ttest_rel(folds, base_folds)
            print(f"Paired t-test ({name} vs Paper LGBM): t={t_stat:.4f}, p={p_val:.4e}")


if __name__ == "__main__":
    run_optimization_pipeline()