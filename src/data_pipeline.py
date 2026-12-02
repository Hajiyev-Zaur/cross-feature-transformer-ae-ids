import os
import json
import glob
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

import config


def signed_log1p(X: np.ndarray) -> np.ndarray:
    """
     sign(x) * ln(1 + |x|).
    """
    arr = np.asarray(X, dtype=np.float64)
    return (np.sign(arr) * np.log1p(np.abs(arr))).astype(np.float32)


def transform_features(X_raw: np.ndarray, scaler: MinMaxScaler, clip: bool = True) -> np.ndarray:
    X_proc = signed_log1p(X_raw) if config.USE_SIGNED_LOG1P else np.asarray(X_raw, dtype=np.float32)
    X_scaled = scaler.transform(X_proc).astype(np.float32)
    if clip:
        X_scaled = np.clip(X_scaled, 0.0, 1.0).astype(np.float32)
    return X_scaled


def find_csv_path(filename: str) -> str:
    direct = os.path.join(config.RAW_DATA_DIR, filename)
    if os.path.exists(direct):
        return direct
    matches = glob.glob(os.path.join("/kaggle/input", "**", filename), recursive=True)
    if not matches:
        raise FileNotFoundError(f"CSV file is not found: {filename}")
    return matches[0]


def clean_label(val: str) -> str:
    s = str(val).strip()
    if s in config.LABEL_CLEAN_MAP:
        return config.LABEL_CLEAN_MAP[s]
    if "Web Attack" in s:
        if "Brute Force" in s:
            return "Web Attack - Brute Force"
        if "XSS" in s:
            return "Web Attack - XSS"
        if "Sql Injection" in s or "SQL Injection" in s:
            return "Web Attack - SQL Injection"
    return s


def load_and_clean_csv(filename: str):
    path = find_csv_path(filename)
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    raw_rows = len(df)
    if "Label" not in df.columns:
        raise ValueError(f"'Label' column is not found: {filename}")

    df["Label"] = df["Label"].apply(clean_label)

    feature_cols = [c for c in df.columns if c != "Label"]
    X_df = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    inf_mask = np.isinf(X_df.values).any(axis=1)
    nan_mask = np.isnan(X_df.values).any(axis=1)
    invalid_mask = inf_mask | nan_mask

    n_inf = int(inf_mask.sum())
    n_nan = int((nan_mask & ~inf_mask).sum())
    n_removed = int(invalid_mask.sum())

    valid_mask = ~invalid_mask
    X_clean = X_df.loc[valid_mask].astype(np.float32).reset_index(drop=True)
    y_clean = df.loc[valid_mask, "Label"].reset_index(drop=True)

    stats = {
        "file": filename,
        "raw_rows": raw_rows,
        "removed_inf": n_inf,
        "removed_nan_only": n_nan,
        "removed_total": n_removed,
        "clean_rows": len(X_clean),
        "benign_rows": int((y_clean == "BENIGN").sum()),
        "attack_rows": int((y_clean != "BENIGN").sum()),
    }
    return X_clean, y_clean, stats


def run_data_pipeline():
    for d in [config.PROCESSED_DIR, config.ARTIFACTS_DIR, config.TABLES_DIR]:
        os.makedirs(d, exist_ok=True)

    file_stats = []

    # 1. MONDAY- Train %80, and validation %20 (Chronological, BENIGN only)
    X_mon_list, y_mon_list = [], []
    for fname in config.TRAIN_VAL_FILES:
        X_df, y_s, st = load_and_clean_csv(fname)
        st["split_role"] = "Train (80%) / Val (20%)"
        file_stats.append(st)
        assert (y_s == "BENIGN").all(), f"{fname} Unexpected attack tag inside!"
        X_mon_list.append(X_df)
        y_mon_list.append(y_s)

    X_monday = pd.concat(X_mon_list, ignore_index=True)
    split_idx = int(len(X_monday) * (1.0 - config.VAL_FRACTION_OF_MONDAY))

    X_train_df = X_monday.iloc[:split_idx].copy()
    X_val_df = X_monday.iloc[split_idx:].copy()

    # 2. Tuesday, friday -->held-out test
    X_test_list, y_test_list, day_test_list = [], [], []
    for fname in config.TEST_FILES:
        X_df, y_s, st = load_and_clean_csv(fname)
        st["split_role"] = "Held-Out Test"
        file_stats.append(st)
        day_name = fname.split("-")[0]
        X_test_list.append(X_df)
        y_test_list.append(y_s)
        day_test_list.append(pd.Series([day_name] * len(X_df)))

    X_test_df = pd.concat(X_test_list, ignore_index=True)
    y_test_str = pd.concat(y_test_list, ignore_index=True)
    day_test_str = pd.concat(day_test_list, ignore_index=True)

    assert list(X_train_df.columns) == list(X_test_df.columns), "Column mismatch!"
    all_raw_features = list(X_train_df.columns)

    # 3. Detect fixed columns only via X_train
    train_min = X_train_df.min(axis=0)
    train_max = X_train_df.max(axis=0)
    train_range = train_max - train_min
    constant_cols = list(train_range[train_range == 0].index)
    kept_cols = [c for c in all_raw_features if c not in constant_cols]

    print(f"\nTotal raw features       : {len(all_raw_features)}")
    print(f"Removed constant columns : {len(constant_cols)} -> {constant_cols}")
    print(f"Retained features        : {len(kept_cols)}")

    X_train_df = X_train_df[kept_cols]
    X_val_df = X_val_df[kept_cols]
    X_test_df = X_test_df[kept_cols]

    # 4. Signed LOG1P + min-max scaling (only FIT on X_TRAIN)
    X_train_pre = signed_log1p(X_train_df.values) if config.USE_SIGNED_LOG1P else X_train_df.values.astype(np.float32)
    X_val_pre = signed_log1p(X_val_df.values) if config.USE_SIGNED_LOG1P else X_val_df.values.astype(np.float32)
    X_test_pre = signed_log1p(X_test_df.values) if config.USE_SIGNED_LOG1P else X_test_df.values.astype(np.float32)

    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    X_train_scaled = scaler.fit_transform(X_train_pre).astype(np.float32)
    X_val_raw_scaled = scaler.transform(X_val_pre).astype(np.float32)
    X_test_raw_scaled = scaler.transform(X_test_pre).astype(np.float32)

    # out-of-range analysis
    val_oor_rate = float(((X_val_raw_scaled < 0.0) | (X_val_raw_scaled > 1.0)).mean())
    test_oor_rate = float(((X_test_raw_scaled < 0.0) | (X_test_raw_scaled > 1.0)).mean())
    test_oor_rows_benign = float(
        ((X_test_raw_scaled[y_test_str.values == "BENIGN"] < 0.0) |
         (X_test_raw_scaled[y_test_str.values == "BENIGN"] > 1.0)).any(axis=1).mean()
    )
    test_oor_rows_attack = float(
        ((X_test_raw_scaled[y_test_str.values != "BENIGN"] < 0.0) |
         (X_test_raw_scaled[y_test_str.values != "BENIGN"] > 1.0)).any(axis=1).mean()
    )

    # [0, 1] clipping (Sigmoid output and guarantee that s_i <= sqrt(d))
    X_val_scaled = np.clip(X_val_raw_scaled, 0.0, 1.0).astype(np.float32)
    X_test_scaled = np.clip(X_test_raw_scaled, 0.0, 1.0).astype(np.float32)

    y_test_bin = (y_test_str.values != "BENIGN").astype(np.int32)
    train_zero_vecs = int((np.linalg.norm(X_train_scaled, axis=1) == 0).sum())
    test_zero_vecs = int((np.linalg.norm(X_test_scaled, axis=1) == 0).sum())

    #---
    joblib.dump(scaler, os.path.join(config.ARTIFACTS_DIR, "scaler.joblib"))
    np.save(os.path.join(config.PROCESSED_DIR, "X_train.npy"), X_train_scaled)
    np.save(os.path.join(config.PROCESSED_DIR, "X_val.npy"), X_val_scaled)
    np.save(os.path.join(config.PROCESSED_DIR, "X_test.npy"), X_test_scaled)
    np.save(os.path.join(config.PROCESSED_DIR, "y_test_bin.npy"), y_test_bin)
    np.save(os.path.join(config.PROCESSED_DIR, "y_test_str.npy"), y_test_str.values.astype(str))
    np.save(os.path.join(config.PROCESSED_DIR, "day_test_str.npy"), day_test_str.values.astype(str))

    #----
    rng = np.random.default_rng(config.RANDOM_SEED)
    demo_indices = []
    for cls in sorted(y_test_str.unique()):
        cls_idx = np.where(y_test_str.values == cls)[0]
        take = min(len(cls_idx), config.DEMO_SAMPLES_PER_CLASS)
        chosen = rng.choice(cls_idx, size=take, replace=False)
        demo_indices.extend(chosen.tolist())

    demo_df = X_test_df.iloc[demo_indices].copy()
    demo_df["Label"] = y_test_str.iloc[demo_indices].values
    demo_df["Day"] = day_test_str.iloc[demo_indices].values
    demo_df.to_csv(os.path.join(config.ARTIFACTS_DIR, "demo_test_samples.csv"), index=False)


    file_stats_df = pd.DataFrame(file_stats)
    file_stats_df.to_csv(os.path.join(config.TABLES_DIR, "table1_daily_breakdown.csv"), index=False)

    split_summary = pd.DataFrame([
        {
            "Split": "Training (Monday first 80%)",
            "Benign": len(X_train_scaled),
            "Attack": 0,
            "Total": len(X_train_scaled),
            "Attack_Ratio_Pct": 0.0,
        },
        {
            "Split": "Validation (Monday last 20%)",
            "Benign": len(X_val_scaled),
            "Attack": 0,
            "Total": len(X_val_scaled),
            "Attack_Ratio_Pct": 0.0,
        },
        {
            "Split": "Held-Out Test (Tue-Fri)",
            "Benign": int((y_test_bin == 0).sum()),
            "Attack": int((y_test_bin == 1).sum()),
            "Total": len(X_test_scaled),
            "Attack_Ratio_Pct": round(100.0 * float(y_test_bin.mean()), 2),
        },
    ])
    split_summary.to_csv(os.path.join(config.TABLES_DIR, "table1_split_summary.csv"), index=False)

    feature_table = pd.DataFrame({
        "Feature": all_raw_features,
        "Status": ["Removed (Zero-Variance in Train)" if c in constant_cols else "Retained" for c in all_raw_features],
        "Train_Min": [float(train_min[c]) for c in all_raw_features],
        "Train_Max": [float(train_max[c]) for c in all_raw_features],
    })
    feature_table.to_csv(os.path.join(config.TABLES_DIR, "table7_feature_summary.csv"), index=False)

    attack_counts = y_test_str[y_test_str != "BENIGN"].value_counts().to_dict()
    metadata = {
        "use_signed_log1p": config.USE_SIGNED_LOG1P,
        "n_raw_features": len(all_raw_features),
        "n_kept_features": len(kept_cols),
        "kept_features": kept_cols,
        "constant_features_removed": constant_cols,
        "theoretical_max_l2_score": float(np.sqrt(len(kept_cols))),
        "train_samples": len(X_train_scaled),
        "val_samples": len(X_val_scaled),
        "test_samples": len(X_test_scaled),
        "test_benign_samples": int((y_test_bin == 0).sum()),
        "test_attack_samples": int((y_test_bin == 1).sum()),
        "total_clean_samples": len(X_train_scaled) + len(X_val_scaled) + len(X_test_scaled),
        "total_removed_nan_inf": int(file_stats_df["removed_total"].sum()),
        "val_elementwise_oor_rate": val_oor_rate,
        "test_elementwise_oor_rate": test_oor_rate,
        "test_benign_any_feature_oor_rate": test_oor_rows_benign,
        "test_attack_any_feature_oor_rate": test_oor_rows_attack,
        "train_zero_vectors": train_zero_vecs,
        "test_zero_vectors": test_zero_vecs,
        "test_attack_class_counts": {k: int(v) for k, v in attack_counts.items()},
    }
    with open(os.path.join(config.ARTIFACTS_DIR, "dataset_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(split_summary.to_string(index=False))
    print(f"\nSigned log1p enabled             : {config.USE_SIGNED_LOG1P}")
    print(f"Theoretical max L2 score sqrt(d) : {metadata['theoretical_max_l2_score']:.4f} (d={len(kept_cols)})")
    print(f"Val element-wise [0,1] OOR       : {val_oor_rate*100:.4f}%")
    print(f"Test element-wise [0,1] OOR      : {test_oor_rate*100:.4f}%")
    print(f"Test BENIGN row OOR rate         : {test_oor_rows_benign*100:.2f}%")
    print(f"Test ATTACK row OOR rate         : {test_oor_rows_attack*100:.2f}%")
    print(f"Zero vectors (Train / Test)      : {train_zero_vecs} / {test_zero_vecs}")
    print("\nCompleted.")


if __name__ == "__main__":
    run_data_pipeline()
