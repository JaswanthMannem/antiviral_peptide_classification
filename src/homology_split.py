import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, matthews_corrcoef
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from src.config import load_config
from src.features import build_augmented_datasets

CFG = load_config()
OPT_DIR = CFG["paths"]["optimized_results_dir"]


def kmer_set(seq: str, k: int = 3) -> set[str]:
    if len(seq) < k:
        return {seq}
    return {seq[i:i + k] for i in range(len(seq) - k + 1)}


def filter_non_homologous_test(train_seqs: list[str], test_seqs: list[str], max_jaccard: float = 0.25) -> np.ndarray:
    """
    Removes test sequences sharing high 3-mer Jaccard similarity (> max_jaccard,
    roughly analogous to ~45-50% sequence identity) with any training sequence.
    """
    train_kmers = [kmer_set(s, k=3) for s in train_seqs]
    inv_idx: dict[str, set[int]] = {}
    for idx, ks in enumerate(train_kmers):
        for km in ks:
            inv_idx.setdefault(km, set()).add(idx)

    keep_mask = np.ones(len(test_seqs), dtype=bool)
    for t_idx, t_seq in enumerate(test_seqs):
        t_ks = kmer_set(t_seq, k=3)
        if not t_ks:
            continue
        candidates = set()
        for km in t_ks:
            candidates.update(inv_idx.get(km, ()))
        for c_idx in candidates:
            c_ks = train_kmers[c_idx]
            inter = len(t_ks & c_ks)
            union = len(t_ks | c_ks)
            if union > 0 and (inter / union) > max_jaccard:
                keep_mask[t_idx] = False
                break
    return keep_mask


def run_homology_audit():
    X_tr_aug, y_tr, X_te_aug, y_te, train_seqs, test_seqs = build_augmented_datasets()
    base_cols = [c for c in X_tr_aug.columns if not c.startswith("bio_")]

    keep_mask = filter_non_homologous_test(train_seqs, test_seqs, max_jaccard=0.25)
    print(f"Strict Non-Homologous Test Set: kept {keep_mask.sum()} / {len(test_seqs)} sequences")

    paper_lgbm = ImbPipeline([
        ("smote", SMOTE(random_state=42)),
        ("clf", LGBMClassifier(
            colsample_bytree=0.9, learning_rate=0.2, max_depth=7,
            n_estimators=200, num_leaves=127, subsample=0.8,
            subsample_freq=1, random_state=42, verbose=-1, n_jobs=-1
        ))
    ])
    paper_lgbm.fit(X_tr_aug[base_cols], y_tr)

    results = []
    for split_name, mask in [("Original_90pct_Test", np.ones(len(y_te), dtype=bool)), ("Strict_NonHomologous_Test", keep_mask)]:
        pred = paper_lgbm.predict(X_te_aug[base_cols].iloc[mask])
        prob = paper_lgbm.predict_proba(X_te_aug[base_cols].iloc[mask])[:, 1]
        results.append({
            "Split": split_name,
            "Samples": int(mask.sum()),
            "Accuracy": round(accuracy_score(y_te[mask], pred), 4),
            "F1": round(f1_score(y_te[mask], pred), 4),
            "ROC_AUC": round(roc_auc_score(y_te[mask], prob), 4),
            "MCC": round(matthews_corrcoef(y_te[mask], pred), 4),
        })

    df_res = pd.DataFrame(results)
    df_res.to_csv(OPT_DIR / "homology_leakage_audit.csv", index=False)
    print("\nHomology Leakage Audit (Paper Baseline LGBM):")
    print(df_res.to_string(index=False))
    return keep_mask


if __name__ == "__main__":
    run_homology_audit()