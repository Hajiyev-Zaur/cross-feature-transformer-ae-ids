import os
import json
from collections import deque
import joblib
import numpy as np
import pandas as pd

import config
from data_pipeline import signed_log1p


class OnlineAdaptiveThreshold:


    def __init__(self, deploy_cfg: dict, alpha: float = 0.08, window_size: int = 30):
        self.tau_0 = float(deploy_cfg["fixed_threshold_val95"])
        self.med = float(deploy_cfg["val_median"])
        self.mad = float(deploy_cfg["val_mad"]) + 1e-8
        self.k_cal = (self.tau_0 - self.med) / self.mad
        self.tau_min = 0.70 * self.tau_0
        self.tau_max = 1.50 * self.tau_0
        self.alpha = alpha
        self.tau = self.tau_0
        self.benign_window = deque(maxlen=window_size)

    def reset(self):
        self.tau = self.tau_0
        self.benign_window.clear()

    def update(self, score: float, is_anomaly: bool) -> float:
        if not is_anomaly:
            self.benign_window.append(float(score))
            if len(self.benign_window) >= 10:
                arr = np.asarray(self.benign_window, dtype=np.float64)
                m_b = float(np.median(arr))
                mad_b = float(1.4826 * np.median(np.abs(arr - m_b))) + 1e-8
                self.med = (1.0 - self.alpha) * self.med + self.alpha * m_b
                self.mad = (1.0 - self.alpha) * self.mad + self.alpha * mad_b
                self.tau = float(np.clip(self.med + self.k_cal * self.mad, self.tau_min, self.tau_max))
        return self.tau


class RealTrafficStreamSimulator:

    def __init__(self, base_dir: str = config.BASE_DIR):
        art_dir = os.path.join(base_dir, "artifacts")
        self.scaler = joblib.load(os.path.join(art_dir, "scaler.joblib"))
        self.demo_df = pd.read_csv(os.path.join(art_dir, "demo_test_samples.csv"))
        with open(os.path.join(art_dir, "deployment_config.json"), "r") as f:
            self.deploy_cfg = json.load(f)

        self.feature_cols = [c for c in self.demo_df.columns if c not in ("Label", "Day")]
        self.attack_classes = sorted([c for c in self.demo_df["Label"].unique() if c != "BENIGN"])
        self.rng = np.random.default_rng(config.RANDOM_SEED)

    def preprocess(self, raw_vec: np.ndarray) -> np.ndarray:
        """signed_log1p -> MinMaxScaler -> clip [0, 1]."""
        arr = np.asarray(raw_vec, dtype=np.float32).reshape(1, -1)
        if config.USE_SIGNED_LOG1P:
            arr = signed_log1p(arr)
        scaled = self.scaler.transform(arr).astype(np.float32)
        return np.clip(scaled, 0.0, 1.0).astype(np.float32)

    def sample_flow(self, label_choice: str = "BENIGN"):
        if label_choice == "Any Attack (Random)":
            subset = self.demo_df[self.demo_df["Label"] != "BENIGN"]
        else:
            subset = self.demo_df[self.demo_df["Label"] == label_choice]

        idx = int(self.rng.integers(0, len(subset)))
        row = subset.iloc[idx]
        raw_vec = row[self.feature_cols].values.astype(np.float32)
        return {
            "raw_vec": raw_vec,
            "true_label": str(row["Label"]),
            "day": str(row["Day"]),
            "is_true_attack": str(row["Label"]) != "BENIGN",
        }
