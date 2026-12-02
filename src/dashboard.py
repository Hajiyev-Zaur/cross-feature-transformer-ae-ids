import os
import sys
import time
import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import config
from models import CrossFeatureTransformerBlock, SamplingAndKLLayer, HybridLoss
from stream_simulator import RealTrafficStreamSimulator, OnlineAdaptiveThreshold

st.set_page_config(
    page_title="Transformer-AE Real-Time IDS Monitor",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 1.2rem; }
    div[data-testid="stMetricValue"] { font-size: 1.65rem; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_system_resources():
    model_path = os.path.join(config.ARTIFACTS_DIR, "models", "transformer_ae_hybrid.keras")
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={
            "CrossFeatureTransformerBlock": CrossFeatureTransformerBlock,
            "SamplingAndKLLayer": SamplingAndKLLayer,
            "HybridLoss": HybridLoss,
        },
    )
    sim = RealTrafficStreamSimulator(config.BASE_DIR)

    # Warmup
    dummy = tf.zeros((1, len(sim.feature_cols)), dtype=tf.float32)
    _ = model(dummy, training=False)
    return model, sim


def run_single_inference(model, sim: RealTrafficStreamSimulator, raw_vec: np.ndarray):
    t0 = time.perf_counter()
    x_scaled = sim.preprocess(raw_vec)
    recon = model(tf.constant(x_scaled, dtype=tf.float32), training=False).numpy()
    diff = np.abs(x_scaled[0] - recon[0])
    score = float(np.linalg.norm(x_scaled[0] - recon[0]))
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return score, latency_ms, diff


def init_state(deploy_cfg: dict):
    if "history" not in st.session_state:
        st.session_state.history = []
    if "adaptive_tracker" not in st.session_state:
        st.session_state.adaptive_tracker = OnlineAdaptiveThreshold(deploy_cfg)


def main():
    model, sim = load_system_resources()
    deploy_cfg = sim.deploy_cfg
    init_state(deploy_cfg)

    tau_fixed = float(deploy_cfg["fixed_threshold_val95"])
    max_bound = float(deploy_cfg["theoretical_max_l2"])

    st.title("🛡️ Cross-Feature Transformer-AE Real-Time Intrusion Detection System")
    st.caption(
        f"Held-Out CIC-IDS2017 Stream Simulator (Tue–Fri) | "
        f"Features: d={len(sim.feature_cols)} | "
        f"Mathematical L2 Bound: [0, √{len(sim.feature_cols)} = {max_bound:.2f}] | "
        f"Validation Calibrated τ₀ = {tau_fixed:.4f}"
    )

    st.sidebar.header("Detection Configuration")
    thresh_mode = st.sidebar.radio(
        "Thresholding Strategy",
        [
            "Fixed Validation 95th Quantile",
            "Adaptive Gated EWMA-MAD",
            "Operator Sensitivity Override (Manual)",
        ],
    )

    if thresh_mode == "Operator Sensitivity Override (Manual)":
        active_tau = st.sidebar.slider(
            "Manual Threshold τ (L2 Norm)",
            min_value=0.05,
            max_value=round(max_bound, 2),
            value=round(tau_fixed, 3),
            step=0.01,
        )
    elif thresh_mode == "Adaptive Gated EWMA-MAD":
        active_tau = st.session_state.adaptive_tracker.tau
        st.sidebar.info(f"Live Adaptive τₜ = **{active_tau:.4f}** (base τ₀ = {tau_fixed:.4f})")
    else:
        active_tau = tau_fixed
        st.sidebar.info(f"Fixed Calibrated τ₀ = **{active_tau:.4f}**")

    st.sidebar.divider()
    st.sidebar.header("Traffic Injection Controls")
    traffic_options = ["BENIGN", "Any Attack (Random)"] + sim.attack_classes
    selected_class = st.sidebar.selectbox("Single-Flow Traffic Class", traffic_options, index=0)

    attack_prob = st.sidebar.slider("Live Stream Attack Ratio", 0.0, 0.8, 0.25, 0.05)
    stream_burst = st.sidebar.slider("Flows per Live Burst", 10, 100, 40, 10)

    col_btn1, col_btn2 = st.sidebar.columns(2)
    send_one = col_btn1.button("Send 1 Flow", type="primary", use_container_width=True)
    run_stream = col_btn2.button("Run Stream", use_container_width=True)

    if st.sidebar.button("Reset Session Log", use_container_width=True):
        st.session_state.history = []
        st.session_state.adaptive_tracker.reset()
        st.rerun()

    # Stream processing
    last_diff = None
    last_record = None

    if send_one:
        sample = sim.sample_flow(selected_class)
        score, lat_ms, diff = run_single_inference(model, sim, sample["raw_vec"])
        is_flagged = score > active_tau

        if thresh_mode == "Adaptive Gated EWMA-MAD":
            st.session_state.adaptive_tracker.update(score, is_flagged)

        rec = {
            "Flow_ID": len(st.session_state.history) + 1,
            "Timestamp": datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "Day": sample["day"],
            "True_Class": sample["true_label"],
            "L2_Score": round(score, 4),
            "Threshold": round(active_tau, 4),
            "Status": "ANOMALY" if is_flagged else "NORMAL",
            "Latency_ms": round(lat_ms, 2),
        }
        st.session_state.history.append(rec)
        last_record = rec
        last_diff = diff

    elif run_stream:
        progress = st.progress(0, text="Processing real held-out CIC-IDS2017 stream...")
        for i in range(stream_burst):
            if np.random.rand() < attack_prob:
                cls_pick = "Any Attack (Random)"
            else:
                cls_pick = "BENIGN"
            sample = sim.sample_flow(cls_pick)

            curr_tau = (
                st.session_state.adaptive_tracker.tau
                if thresh_mode == "Adaptive Gated EWMA-MAD"
                else active_tau
            )
            score, lat_ms, diff = run_single_inference(model, sim, sample["raw_vec"])
            is_flagged = score > curr_tau

            if thresh_mode == "Adaptive Gated EWMA-MAD":
                st.session_state.adaptive_tracker.update(score, is_flagged)

            rec = {
                "Flow_ID": len(st.session_state.history) + 1,
                "Timestamp": datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3],
                "Day": sample["day"],
                "True_Class": sample["true_label"],
                "L2_Score": round(score, 4),
                "Threshold": round(curr_tau, 4),
                "Status": "ANOMALY" if is_flagged else "NORMAL",
                "Latency_ms": round(lat_ms, 2),
            }
            st.session_state.history.append(rec)
            last_record = rec
            last_diff = diff
            progress.progress((i + 1) / stream_burst)
        progress.empty()

    # -----
    if st.session_state.history:
        df_hist = pd.DataFrame(st.session_state.history)
        latest = df_hist.iloc[-1]
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Latest L2 Score", f"{latest['L2_Score']:.4f}", delta=f"Bound ≤ {max_bound:.2f}", delta_color="off")
        k2.metric("Active Threshold τ", f"{latest['Threshold']:.4f}")
        k3.metric("End-to-End Latency", f"{latest['Latency_ms']:.2f} ms")
        k4.metric("Processed Flows", f"{len(df_hist):,}")
        k5.metric("Flagged Alerts", f"{int((df_hist['Status'] == 'ANOMALY').sum()):,}")

        if latest["Status"] == "ANOMALY":
            st.error(
                f"🚨 **INTRUSION ALERT TRIGGERED** — Flow #{latest['Flow_ID']} ({latest['Day']}) | "
                f"L2 Score **{latest['L2_Score']:.4f}** > Threshold **{latest['Threshold']:.4f}** | "
                f"Ground Truth: `{latest['True_Class']}` | Action: Alert Logged & Mitigation Protocol Queued"
            )
        else:
            st.success(
                f"✅ **BENIGN TRAFFIC VERIFIED** — Flow #{latest['Flow_ID']} ({latest['Day']}) | "
                f"L2 Score **{latest['L2_Score']:.4f}** ≤ Threshold **{latest['Threshold']:.4f}** | "
                f"Ground Truth: `{latest['True_Class']}` | No Action Required"
            )

        # ----
        col_left, col_right = st.columns([1.45, 1.0])

        with col_left:
            st.subheader("Live Anomaly Score Trajectory")
            fig1, ax1 = plt.subplots(figsize=(7.6, 3.6), dpi=150)
            window_df = df_hist.tail(80)
            ax1.plot(window_df["Flow_ID"], window_df["L2_Score"], color="#0072B2", lw=1.8, marker="o", markersize=4, label="L2 Reconstruction Error $s_i$")
            ax1.plot(window_df["Flow_ID"], window_df["Threshold"], color="#D55E00", lw=1.8, ls="--", label="Active Threshold $\\tau$")

            flagged_df = window_df[window_df["Status"] == "ANOMALY"]
            if not flagged_df.empty:
                ax1.scatter(flagged_df["Flow_ID"], flagged_df["L2_Score"], color="#D55E00", s=55, zorder=5, label="Triggered Alert")

            ax1.set_xlabel("Incoming Flow Index")
            ax1.set_ylabel("Anomaly Score $s_i = \\|x_i - \\hat{x}_i\\|_2$")
            ax1.set_ylim(0, max(1.2, float(window_df["L2_Score"].max()) * 1.18))
            ax1.grid(True, alpha=0.3)
            ax1.spines["top"].set_visible(False)
            ax1.spines["right"].set_visible(False)
            ax1.legend(loc="upper left", fontsize=8.5, frameon=True)
            fig1.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        with col_right:
            st.subheader("Top-5 Feature Reconstruction Errors")
            if last_diff is not None:
                top_idx = np.argsort(last_diff)[-5:]
                top_feats = [sim.feature_cols[i] for i in top_idx]
                top_vals = last_diff[top_idx]

                fig2, ax2 = plt.subplots(figsize=(5.6, 3.6), dpi=150)
                bar_col = "#D55E00" if latest["Status"] == "ANOMALY" else "#009E73"
                ax2.barh(top_feats, top_vals, color=bar_col, alpha=0.88, edgecolor="black", linewidth=0.4)
                ax2.set_xlabel("Absolute Feature Error $|x_j - \\hat{x}_j|$")
                ax2.set_xlim(0, max(0.15, float(top_vals.max()) * 1.22))
                ax2.grid(True, axis="x", alpha=0.3)
                ax2.spines["top"].set_visible(False)
                ax2.spines["right"].set_visible(False)
                for idx_v, v in enumerate(top_vals):
                    ax2.text(v + 0.005, idx_v, f"{v:.3f}", va="center", fontsize=8.5)
                fig2.tight_layout()
                st.pyplot(fig2)
                plt.close(fig2)
            else:
                st.info("Send a flow or run a stream to view per-feature error attribution.")

        # ----
        st.subheader("Real-Time Security Event Log (Latest 12 Flows)")
        st.dataframe(df_hist.tail(12).iloc[::-1], use_container_width=True, hide_index=True)
    else:
        st.info(
            "Select a traffic class or stream ratio from the sidebar and click **Send 1 Flow** "
            "or **Run Stream** to evaluate real held-out CIC-IDS2017 network flows."
        )


if __name__ == "__main__":
    main()
