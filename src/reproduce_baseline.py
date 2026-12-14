import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    cohen_kappa_score, confusion_matrix, roc_curve
)
from sklearn.ensemble import (
    RandomForestClassifier, BaggingClassifier,
    ExtraTreesClassifier, GradientBoostingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from src.config import load_config

warnings.filterwarnings("ignore")

CFG = load_config()
RAW_DIR = CFG["paths"]["raw_data_dir"]
OUT_DIR = CFG["paths"]["baseline_results_dir"]
FILES = CFG["files"]


def load_feature_csv(file_key: str):
    df = pd.read_csv(RAW_DIR / FILES[file_key])
    non_num = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_num:
        df = df.drop(columns=non_num)

    # In paactrainpos.csv and qostrainpos.csv, the 8,724 negative rows have Target=NaN
    if "Target" in df.columns:
        df["Target"] = df["Target"].fillna(0).astype(int)
        label_col = "Target"
    else:
        label_col = df.columns[-1]
        df[label_col] = df[label_col].fillna(0).astype(int)

    df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = df[label_col].values
    X = df.drop(columns=[label_col])
    return X, y


def get_paper_models():
    """Exact hyperparameter configurations from Table II of the paper."""
    return {
        "RF": RandomForestClassifier(
            max_depth=None, min_samples_leaf=1, min_samples_split=2,
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "LR": LogisticRegression(C=0.001, max_iter=1000, random_state=42),
        "XGB": XGBClassifier(
            colsample_bytree=0.8, gamma=0.2, max_depth=7, learning_rate=0.1,
            min_child_weight=3, n_estimators=200, subsample=0.8,
            random_state=42, eval_metric="logloss", n_jobs=-1
        ),
        "KNN": KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1),
        "Bagging": BaggingClassifier(n_estimators=10, random_state=42, n_jobs=-1),
        "MLP": MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=42),
        "SVC": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42, probability=True),
        "ET": ExtraTreesClassifier(
            bootstrap=False, criterion="entropy", max_depth=None,
            min_samples_leaf=1, min_samples_split=2, n_estimators=200,
            random_state=42, n_jobs=-1
        ),
        "LGBM": LGBMClassifier(
            colsample_bytree=0.9, learning_rate=0.2, max_depth=7,
            n_estimators=200, num_leaves=127, subsample=0.8,
            subsample_freq=1, random_state=42, verbose=-1, n_jobs=-1
        ),
        "GB": GradientBoostingClassifier(
            learning_rate=0.2, max_depth=7, min_samples_leaf=2,
            min_samples_split=2, n_estimators=200, random_state=42
        ),
        "GNB": GaussianNB(),
    }


def evaluate_feature_set(name: str, X_train, y_train, X_test, y_test):
    print(f"\n{'='*65}\nEvaluating Baseline Feature Set: {name} (shape={X_train.shape})\n{'='*65}")
    models = get_paper_models()
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    rows = []
    fold_acc_records = {}

    plt.figure(figsize=(8, 6))

    for model_name, clf in models.items():
        t0 = time.perf_counter()

        # Stratified 10-Fold CV with in-fold SMOTE (saved for paired t-tests)
        cv_accs = []
        for tr_idx, va_idx in skf.split(X_train, y_train):
            pipe = ImbPipeline([("smote", SMOTE(random_state=42)), ("clf", clf)])
            pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            va_pred = pipe.predict(X_train.iloc[va_idx])
            cv_accs.append(accuracy_score(y_train[va_idx], va_pred))
        fold_acc_records[model_name] = cv_accs

        # Full train fit (with SMOTE) & Independent Test Evaluation
        full_pipe = ImbPipeline([("smote", SMOTE(random_state=42)), ("clf", clf)])
        full_pipe.fit(X_train, y_train)
        y_pred = full_pipe.predict(X_test)
        y_prob = full_pipe.predict_proba(X_test)[:, 1]
        elapsed = time.perf_counter() - t0

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        mcc = matthews_corrcoef(y_test, y_pred)
        kappa = cohen_kappa_score(y_test, y_pred)

        rows.append({
            "Model": model_name,
            "CV_Acc_Mean": round(np.mean(cv_accs), 4),
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1": round(f1, 4),
            "ROC_AUC": round(auc, 4),
            "PR_AUC": round(pr_auc, 4),
            "MCC": round(mcc, 4),
            "Kappa": round(kappa, 4),
            "Time_s": round(elapsed, 2),
        })
        print(f"{model_name:<8} | Acc={acc:.4f} | F1={f1:.4f} | AUC={auc:.4f} | MCC={mcc:.4f} | {elapsed:.2f}s")

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.2f})")

        if model_name == "LGBM":
            cm = confusion_matrix(y_test, y_pred, normalize="true") * 100
            np.save(OUT_DIR / f"cm_lgbm_{name}.npy", cm)

    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Baseline ROC Curves — {name}")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"roc_{name}.png", dpi=300)
    plt.close()

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / f"baseline_{name}.csv", index=False)
    pd.DataFrame(fold_acc_records).to_csv(OUT_DIR / f"cv_folds_{name}.csv", index=False)
    return res_df


def main():
    X_tr_aac, y_tr = load_feature_csv("aac_train")
    X_te_aac, y_te = load_feature_csv("aac_test")

    X_tr_paac, _ = load_feature_csv("paac_train")
    X_te_paac, _ = load_feature_csv("paac_test")

    X_tr_qso, _ = load_feature_csv("qso_train")
    X_te_qso, _ = load_feature_csv("qso_test")

    X_tr_merged = pd.concat([X_tr_aac, X_tr_paac, X_tr_qso], axis=1)
    X_te_merged = pd.concat([X_te_aac, X_te_paac, X_te_qso], axis=1)
    X_tr_merged = X_tr_merged.loc[:, ~X_tr_merged.columns.duplicated()]
    X_te_merged = X_te_merged.loc[:, ~X_te_merged.columns.duplicated()]

    datasets = {
        "AAC": (X_tr_aac, y_tr, X_te_aac, y_te),
        "PAAC": (X_tr_paac, y_tr, X_te_paac, y_te),
        "QSO": (X_tr_qso, y_tr, X_te_qso, y_te),
        "Merged": (X_tr_merged, y_tr, X_te_merged, y_te),
    }

    for name, (xtr, ytr, xte, yte) in datasets.items():
        evaluate_feature_set(name, xtr, ytr, xte, yte)


if __name__ == "__main__":
    main()