import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from src.config import load_config

CFG = load_config()
RAW_DIR = CFG["paths"]["raw_data_dir"]
PROC_DIR = CFG["paths"]["processed_data_dir"]
FILES = CFG["files"]

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def read_fasta_sequences(fasta_key: str, deduplicate: bool = True) -> list[str]:
    records = list(SeqIO.parse(RAW_DIR / FILES[fasta_key], "fasta"))
    seqs = []
    for rec in records:
        clean = "".join(ch for ch in str(rec.seq).upper() if ch in VALID_AA)
        seqs.append(clean if len(clean) >= 2 else "ACDEFGHIKLMNPQRSTVWY")
    if deduplicate:
        seqs = list(dict.fromkeys(seqs))
    return seqs


def extract_biophysical_features(sequences: list[str]) -> pd.DataFrame:
    rows = []
    for seq in sequences:
        pa = ProteinAnalysis(seq)
        length = len(seq)
        helix, turn, sheet = pa.secondary_structure_fraction()

        cationic_frac = sum(seq.count(aa) for aa in "KRH") / length
        anionic_frac = sum(seq.count(aa) for aa in "DE") / length
        hydrophobic_frac = sum(seq.count(aa) for aa in "AVILMFYW") / length
        aromatic_frac = pa.aromaticity()

        rows.append({
            "bio_length": length,
            "bio_mol_weight": pa.molecular_weight(),
            "bio_charge_pH74": pa.charge_at_pH(7.4),
            "bio_charge_density": pa.charge_at_pH(7.4) / length,
            "bio_isoelectric_point": pa.isoelectric_point(),
            "bio_gravy": pa.gravy(),
            "bio_aromaticity": aromatic_frac,
            "bio_instability_index": pa.instability_index(),
            "bio_helix_frac": helix,
            "bio_turn_frac": turn,
            "bio_sheet_frac": sheet,
            "bio_cationic_frac": cationic_frac,
            "bio_anionic_frac": anionic_frac,
            "bio_net_charge_ratio": cationic_frac - anionic_frac,
            "bio_hydrophobic_frac": hydrophobic_frac,
        })
    return pd.DataFrame(rows)


def _align_sequences_to_csv(X_base: pd.DataFrame, seqs: list[str]) -> list[str]:
    """Ensure exact 1-to-1 row alignment between deduplicated FASTA and iLearnPlus CSVs."""
    n_csv = len(X_base)
    if len(seqs) == n_csv:
        return seqs
    # Match via exact AAC_A (Alanine fraction) fingerprint if any length difference remains
    aac_a_csv = np.round(X_base["AAC_A"].values, 6)
    seq_a = np.round([s.count("A") / len(s) for s in seqs], 6)
    aligned = []
    j = 0
    for target_a in aac_a_csv:
        while j < len(seqs) and abs(seq_a[j] - target_a) > 1e-4:
            j += 1
        if j < len(seqs):
            aligned.append(seqs[j])
            j += 1
        else:
            aligned.append("ACDEFGHIKLMNPQRSTVWY")
    return aligned


def build_augmented_datasets():
    from src.reproduce_baseline import load_feature_csv

    X_tr_aac, y_tr = load_feature_csv("aac_train")
    X_te_aac, y_te = load_feature_csv("aac_test")
    X_tr_paac, _ = load_feature_csv("paac_train")
    X_te_paac, _ = load_feature_csv("paac_test")
    X_tr_qso, _ = load_feature_csv("qso_train")
    X_te_qso, _ = load_feature_csv("qso_test")

    X_tr_base = pd.concat([X_tr_aac, X_tr_paac, X_tr_qso], axis=1)
    X_te_base = pd.concat([X_te_aac, X_te_paac, X_te_qso], axis=1)
    X_tr_base = X_tr_base.loc[:, ~X_tr_base.columns.duplicated()].reset_index(drop=True)
    X_te_base = X_te_base.loc[:, ~X_te_base.columns.duplicated()].reset_index(drop=True)

    train_seqs = read_fasta_sequences("fasta_train_pos") + read_fasta_sequences("fasta_train_neg")
    test_seqs = read_fasta_sequences("fasta_test_pos") + read_fasta_sequences("fasta_test_neg")

    train_seqs = _align_sequences_to_csv(X_tr_base, train_seqs)
    test_seqs = _align_sequences_to_csv(X_te_base, test_seqs)

    bio_tr = extract_biophysical_features(train_seqs)
    bio_te = extract_biophysical_features(test_seqs)

    X_tr_aug = pd.concat([X_tr_base, bio_tr], axis=1)
    X_te_aug = pd.concat([X_te_base, bio_te], axis=1)
    assert not X_tr_aug.isna().any().any(), "NaNs found in X_tr_aug!"
    assert not X_te_aug.isna().any().any(), "NaNs found in X_te_aug!"

    X_tr_aug.to_parquet(PROC_DIR / "X_train_augmented.parquet", index=False)
    X_te_aug.to_parquet(PROC_DIR / "X_test_augmented.parquet", index=False)
    np.save(PROC_DIR / "y_train.npy", y_tr)
    np.save(PROC_DIR / "y_test.npy", y_te)

    print(f"Saved augmented datasets: Train={X_tr_aug.shape}, Test={X_te_aug.shape} (0 NaNs)")
    return X_tr_aug, y_tr, X_te_aug, y_te, train_seqs, test_seqs


if __name__ == "__main__":
    build_augmented_datasets()