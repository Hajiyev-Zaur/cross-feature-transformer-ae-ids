import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
)

import config

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETTE = {
    "transformer_ae_hybrid": "#0072B2",
    "vae": "#D55E00",
    "vanilla_ae": "#009E73",
    "isolation_forest": "#CC79A7",
    "ocsvm": "#E69F00",
    "ablation": "#56B4E9",
}


def load_scores(exp_name: str):
    sdir = os.path.join(config.ARTIFACTS_DIR, "scores")
    val_s = np.load(os.path.join(sdir, f"{exp_name}_val_scores.npy"))
    test_s = np.load(os.path.join(sdir, f"{exp_name}_test_scores.npy"))
    return val_s, test_s


def adaptive_gated_ewma_mad(
    val_scores: np.ndarray,
    test_scores: np.ndarray,
    quantile: float = config.VAL_THRESHOLD_QUANTILE,
    alpha: float = config.ADAPTIVE_ALPHA,
    block_size: int = config.ADAPTIVE_BLOCK_SIZE,
    min_benign_frac: float = config.ADAPTIVE_MIN_BENIGN_FRAC,
):
    tau_0 = float(np.quantile(val_scores, quantile))
    med = float(np.median(val_scores))
    mad = float(1.4826 * np.median(np.abs(val_scores - med))) + 1e-8
    k_cal = (tau_0 - med) / mad

    tau_min = 0.70 * tau_0
    tau_max = 1.50 * tau_0

    n = len(test_scores)
    preds = np.zeros(n, dtype=np.int32)
    tau_trace = np.zeros(n, dtype=np.float32)

    tau = tau_0
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        blk = test_scores[start:end]
        blk_pred = (blk > tau).astype(np.int32)
        preds[start:end] = blk_pred
        tau_trace[start:end] = tau

        benign_blk = blk[blk_pred == 0]
        if len(benign_blk) >= int(min_benign_frac * len(blk)):
            m_b = float(np.median(benign_blk))
            mad_b = float(1.4826 * np.median(np.abs(benign_blk - m_b))) + 1e-8
            med = (1.0 - alpha) * med + alpha * m_b
            mad = (1.0 - alpha) * mad + alpha * mad_b
            tau = float(np.clip(med + k_cal * mad, tau_min, tau_max))

    return preds, tau_trace, tau_0


def compute_binary_metrics(y_true, scores, y_pred):
    return {
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_true, scores)),
        "PR_AUC": float(average_precision_score(y_true, scores)),
        "Normal_Precision": float(precision_score(1 - y_true, 1 - y_pred, zero_division=0)),
        "Normal_Recall": float(recall_score(1 - y_true, 1 - y_pred, zero_division=0)),
        "Normal_F1": float(f1_score(1 - y_true, 1 - y_pred, zero_division=0)),
    }


def save_latex_table(df: pd.DataFrame, filename: str, caption: str, label: str, float_fmt="%.3f"):
    path = os.path.join(config.TABLES_DIR, filename)
    latex_str = df.to_latex(
        index=False,
        float_format=float_fmt,
        escape=True,
        caption=caption,
        label=label,
        position="htbp",
    )
    with open(path, "w") as f:
        f.write(latex_str)


def save_figure(fig, base_name: str):
    png_path = os.path.join(config.FIGURES_DIR, f"{base_name}.png")
    pdf_path = os.path.join(config.FIGURES_DIR, f"{base_name}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  {base_name}.png & .pdf")


def downsample_curve(x, y, max_pts=2000):
    if len(x) <= max_pts:
        return x, y
    idx = np.unique(np.linspace(0, len(x) - 1, max_pts).astype(int))
    return x[idx], y[idx]


def run_evaluation():
    
    y_test_bin = np.load(os.path.join(config.PROCESSED_DIR, "y_test_bin.npy"))
    y_test_str = np.load(os.path.join(config.PROCESSED_DIR, "y_test_str.npy"), allow_pickle=True)
    day_test_str = np.load(os.path.join(config.PROCESSED_DIR, "day_test_str.npy"), allow_pickle=True)

    with open(os.path.join(config.ARTIFACTS_DIR, "dataset_metadata.json"), "r") as f:
        meta = json.load(f)

    # 1
    baseline_specs = [
        ("transformer_ae_hybrid", "Transformer-AE (Proposed, Fixed Val95)"),
        ("vanilla_ae", "Vanilla Autoencoder (MSE)"),
        ("vae", "Variational Autoencoder (VAE)"),
        ("isolation_forest", "Isolation Forest"),
        ("ocsvm", "One-Class SVM (Nystroem-SGD)"),
    ]
    table3_rows, cached_scores = [], {}
    for key, label in baseline_specs:
        val_s, test_s = load_scores(key)
        cached_scores[key] = (val_s, test_s)
        tau = float(np.quantile(val_s, config.VAL_THRESHOLD_QUANTILE))
        y_pred = (test_s > tau).astype(np.int32)
        m = compute_binary_metrics(y_test_bin, test_s, y_pred)
        table3_rows.append({
            "Model": label,
            "Threshold": round(tau, 4),
            "Anom_Prec": round(m["Precision"], 3),
            "Anom_Rec": round(m["Recall"], 3),
            "Anom_F1": round(m["F1"], 3),
            "Norm_F1": round(m["Normal_F1"], 3),
            "ROC_AUC": round(m["ROC_AUC"], 3),
            "PR_AUC": round(m["PR_AUC"], 3),
        })

    main_val_s, main_test_s = cached_scores["transformer_ae_hybrid"]
    main_tau_fixed = float(np.quantile(main_val_s, config.VAL_THRESHOLD_QUANTILE))
    main_pred_fixed = (main_test_s > main_tau_fixed).astype(np.int32)

    main_pred_adapt, main_tau_trace, _ = adaptive_gated_ewma_mad(main_val_s, main_test_s)
    m_adapt = compute_binary_metrics(y_test_bin, main_test_s, main_pred_adapt)
    table3_rows.insert(1, {
        "Model": "Transformer-AE (Proposed, Adaptive EWMA-MAD)",
        "Threshold": round(float(np.mean(main_tau_trace)), 4),
        "Anom_Prec": round(m_adapt["Precision"], 3),
        "Anom_Rec": round(m_adapt["Recall"], 3),
        "Anom_F1": round(m_adapt["F1"], 3),
        "Norm_F1": round(m_adapt["Normal_F1"], 3),
        "ROC_AUC": round(m_adapt["ROC_AUC"], 3),
        "PR_AUC": round(m_adapt["PR_AUC"], 3),
    })

    df_table3 = pd.DataFrame(table3_rows)
    df_table3.to_csv(os.path.join(config.TABLES_DIR, "table3_baseline_comparison.csv"), index=False)
    save_latex_table(
        df_table3,
        "table3_baseline_comparison.tex",
        "Held-out test performance comparison against unsupervised baselines on CIC-IDS2017 (Tuesday--Friday).",
        "tab:baselines",
    )

    # 2.
    ablation_specs = [
        ("Architecture", "w/o Cross-Feature Attention (Hybrid, d=0.4)", "ablation_no_attn_hybrid", "fixed"),
        ("Architecture", "w/ Cross-Feature Attention (Full Proposed)", "transformer_ae_hybrid", "fixed"),
        ("Loss Function", "MSE Only (lambda = 1.0, 0.0, 0.0)", "ablation_loss_mse", "fixed"),
        ("Loss Function", "MAE Only (lambda = 0.0, 1.0, 0.0)", "ablation_loss_mae", "fixed"),
        ("Loss Function", "MSE + MAE (lambda = 0.5, 0.5, 0.0)", "ablation_loss_mse_mae", "fixed"),
        ("Loss Function", "Hybrid: MSE + MAE + Cosine (0.5, 0.3, 0.2)", "transformer_ae_hybrid", "fixed"),
        ("Regularization", "Dense Dropout = 0.0", "ablation_dropout_00", "fixed"),
        ("Regularization", "Dense Dropout = 0.2", "ablation_dropout_02", "fixed"),
        ("Regularization", "Dense Dropout = 0.4 (Proposed)", "transformer_ae_hybrid", "fixed"),
        ("Thresholding", "Fixed Validation 95th Quantile", "transformer_ae_hybrid", "fixed"),
        ("Thresholding", "Adaptive Gated EWMA-MAD", "transformer_ae_hybrid", "adaptive"),
    ]
    table4_rows = []
    for group, variant, key, mode in ablation_specs:
        val_s, test_s = load_scores(key)
        if mode == "fixed":
            tau = float(np.quantile(val_s, config.VAL_THRESHOLD_QUANTILE))
            y_pred = (test_s > tau).astype(np.int32)
        else:
            y_pred = main_pred_adapt
        m = compute_binary_metrics(y_test_bin, test_s, y_pred)
        table4_rows.append({
            "Ablation_Axis": group,
            "Configuration": variant,
            "Anom_Prec": round(m["Precision"], 3),
            "Anom_Rec": round(m["Recall"], 3),
            "Anom_F1": round(m["F1"], 3),
            "ROC_AUC": round(m["ROC_AUC"], 3),
            "PR_AUC": round(m["PR_AUC"], 3),
        })
    df_table4 = pd.DataFrame(table4_rows)
    df_table4.to_csv(os.path.join(config.TABLES_DIR, "table4_ablation_study.csv"), index=False)
    save_latex_table(
        df_table4,
        "table4_ablation_study.tex",
        "Ablation study evaluating the cross-feature Transformer block, hybrid loss components, dropout rate, and thresholding strategy.",
        "tab:ablation",
    )

    # 3. TABLE 5
    vae_val_s, vae_test_s = cached_scores["vae"]
    vae_pred = (vae_test_s > float(np.quantile(vae_val_s, config.VAL_THRESHOLD_QUANTILE))).astype(np.int32)
    van_val_s, van_test_s = cached_scores["vanilla_ae"]
    van_pred = (van_test_s > float(np.quantile(van_val_s, config.VAL_THRESHOLD_QUANTILE))).astype(np.int32)

    attack_classes = sorted(
        [c for c in np.unique(y_test_str) if c != "BENIGN"],
        key=lambda c: int((y_test_str == c).sum()),
        reverse=True,
    )
    table5_rows = []
    for cls in attack_classes:
        mask = (y_test_str == cls)
        table5_rows.append({
            "Attack_Class": cls,
            "Support": int(mask.sum()),
            "Mean_L2_Score": round(float(main_test_s[mask].mean()), 3),
            "TF_AE_Fixed_Rec": round(float(main_pred_fixed[mask].mean()), 3),
            "TF_AE_Adapt_Rec": round(float(main_pred_adapt[mask].mean()), 3),
            "Vanilla_AE_Rec": round(float(van_pred[mask].mean()), 3),
            "VAE_Rec": round(float(vae_pred[mask].mean()), 3),
        })
    df_table5 = pd.DataFrame(table5_rows)
    df_table5.to_csv(os.path.join(config.TABLES_DIR, "table5_per_class_recall.csv"), index=False)
    save_latex_table(
        df_table5,
        "table5_per_class_recall.tex",
        "Per-class detection recall across all 14 unseen attack types in the held-out CIC-IDS2017 test set (Tuesday--Friday).",
        "tab:per_class",
    )


    ###
    hdir = os.path.join(config.ARTIFACTS_DIR, "histories")
    with open(os.path.join(hdir, "transformer_ae_hybrid_history.json")) as f:
        h_tf = json.load(f)
    with open(os.path.join(hdir, "ablation_no_attn_hybrid_history.json")) as f:
        h_noattn = json.load(f)
    with open(os.path.join(hdir, "ablation_dropout_02_history.json")) as f:
        h_d02 = json.load(f)
    with open(os.path.join(hdir, "ablation_dropout_00_history.json")) as f:
        h_d00 = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
    ep_tf = np.arange(1, len(h_tf["loss"]) + 1)
    axes[0].plot(ep_tf, h_tf["loss"], label="Training Hybrid Loss", color=PALETTE["transformer_ae_hybrid"], lw=2.1)
    axes[0].plot(ep_tf, h_tf["val_loss"], label="Validation Hybrid Loss", color=PALETTE["vae"], lw=2.1, ls="--")
    axes[0].set_title("(a) Proposed Transformer-AE Convergence")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Hybrid Loss (Log Scale)")
    axes[0].set_yscale("log")
    axes[0].legend(frameon=True)

    axes[1].plot(ep_tf, h_tf["val_loss"], label="Transformer-AE (d=0.4, Proposed)", color=PALETTE["transformer_ae_hybrid"], lw=2.1)
    axes[1].plot(np.arange(1, len(h_noattn["val_loss"]) + 1), h_noattn["val_loss"], label="w/o Attention (d=0.4)", color=PALETTE["vae"], lw=1.9, ls="--")
    axes[1].plot(np.arange(1, len(h_d02["val_loss"]) + 1), h_d02["val_loss"], label="Transformer-AE (d=0.2)", color=PALETTE["vanilla_ae"], lw=1.9, ls="-.")
    axes[1].plot(np.arange(1, len(h_d00["val_loss"]) + 1), h_d00["val_loss"], label="Transformer-AE (d=0.0)", color=PALETTE["ocsvm"], lw=1.8, ls=":")
    axes[1].set_title("(b) Validation Hybrid Loss Across Ablations")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Hybrid Loss (Log Scale)")
    axes[1].set_yscale("log")
    axes[1].legend(frameon=True, fontsize=9)

    fig.tight_layout()
    save_figure(fig, "fig2_training_convergence")

    #
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    curve_models = [
        ("transformer_ae_hybrid", "Transformer-AE (Proposed)", "-", 2.3),
        ("vae", "VAE", "--", 1.9),
        ("vanilla_ae", "Vanilla AE", "-.", 1.9),
        ("isolation_forest", "Isolation Forest", ":", 1.9),
        ("ocsvm", "One-Class SVM", (0, (3, 1, 1, 1)), 1.8),
    ]
    for key, label, ls, lw in curve_models:
        _, ts = cached_scores[key]
        fpr, tpr, _ = roc_curve(y_test_bin, ts)
        roc_val = roc_auc_score(y_test_bin, ts)
        fpr_d, tpr_d = downsample_curve(fpr, tpr, 2000)
        axes[0].plot(fpr_d, tpr_d, label=f"{label} (AUC = {roc_val:.3f})", color=PALETTE[key], ls=ls, lw=lw)

        prec, rec, _ = precision_recall_curve(y_test_bin, ts)
        pr_val = average_precision_score(y_test_bin, ts)
        rec_d, prec_d = downsample_curve(rec, prec, 2000)
        axes[1].plot(rec_d, prec_d, label=f"{label} (AP = {pr_val:.3f})", color=PALETTE[key], ls=ls, lw=lw)

    axes[0].plot([0, 1], [0, 1], color="gray", lw=1.0, ls="--", alpha=0.7)
    axes[0].set_title("(a) Receiver Operating Characteristic (ROC)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_xlim(-0.01, 1.01)
    axes[0].set_ylim(-0.01, 1.02)
    axes[0].legend(loc="lower right", frameon=True)

    baseline_pos_rate = float(y_test_bin.mean())
    axes[1].axhline(baseline_pos_rate, color="gray", lw=1.0, ls="--", alpha=0.7, label=f"No-Skill ({baseline_pos_rate:.3f})")
    axes[1].set_title("(b) Precision–Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_xlim(-0.01, 1.01)
    axes[1].set_ylim(0.0, 1.03)
    axes[1].legend(loc="lower left", frameon=True)

    fig.tight_layout()
    save_figure(fig, "fig3_roc_pr_curves")

    #
    cm_fixed = confusion_matrix(y_test_bin, main_pred_fixed)
    cm_fixed_pct = cm_fixed.astype(np.float64) / cm_fixed.sum(axis=1, keepdims=True) * 100.0

    cm_adapt = confusion_matrix(y_test_bin, main_pred_adapt)
    cm_adapt_pct = cm_adapt.astype(np.float64) / cm_adapt.sum(axis=1, keepdims=True) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), constrained_layout=True)
    classes = ["Normal\n(Benign)", "Anomaly\n(Attack)"]

    panels = [
        (axes[0], cm_fixed, cm_fixed_pct, f"(a) Fixed Val95 ($\\tau$ = {main_tau_fixed:.3f})"),
        (axes[1], cm_adapt, cm_adapt_pct, f"(b) Adaptive EWMA-MAD (mean $\\tau$ = {np.mean(main_tau_trace):.3f})"),
    ]
    im_ref = None
    for ax, cm_r, cm_p, title in panels:
        im_ref = ax.imshow(cm_p, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(classes)
        ax.set_yticklabels(classes)
        ax.set_xlabel("Predicted Label")
        ax.set_title(title)
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                color = "white" if cm_p[i, j] > 55 else "black"
                ax.text(
                    j, i,
                    f"{cm_p[i, j]:.2f}%\n({cm_r[i, j]:,})",
                    ha="center", va="center", color=color, fontsize=11, fontweight="bold"
                )
    axes[0].set_ylabel("True Label")
    cbar = fig.colorbar(im_ref, ax=axes, shrink=0.88, pad=0.02)
    cbar.set_label("Row-Normalized Percentage (%)")
    save_figure(fig, "fig4_confusion_matrix")

    #
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    max_bound = float(meta["theoretical_max_l2_score"])
    normal_sc = main_test_s[y_test_bin == 0]
    attack_sc = main_test_s[y_test_bin == 1]

    bins = np.linspace(0.0, min(max_bound, float(np.percentile(main_test_s, 99.9)) * 1.15), 90)
    axes[0].hist(normal_sc, bins=bins, density=True, alpha=0.55, color="#009E73", label=f"Normal (median={np.median(normal_sc):.3f})")
    axes[0].hist(attack_sc, bins=bins, density=True, alpha=0.55, color="#D55E00", label=f"Attack (median={np.median(attack_sc):.3f})")
    axes[0].axvline(main_tau_fixed, color="#0072B2", ls="--", lw=2.0, label=f"Fixed Val95 ($\\tau$={main_tau_fixed:.3f})")
    axes[0].set_yscale("log")
    axes[0].set_title("(a) Held-Out Test $L_2$ Anomaly Score Distribution")
    axes[0].set_xlabel(f"Reconstruction Error $s_i = \\|x_i - \\hat{{x}}_i\\|_2$ (Bound $\\sqrt{{68}}={max_bound:.2f}$)")
    axes[0].set_ylabel("Density (Log Scale)")
    axes[0].legend(frameon=True)

    step = max(1, len(main_tau_trace) // 2000)
    x_idx = np.arange(0, len(main_tau_trace), step) / 1e6
    axes[1].plot(x_idx, main_tau_trace[::step], color="#0072B2", lw=2.0, label="Adaptive Gated EWMA-MAD $\\tau_t$")
    axes[1].axhline(main_tau_fixed, color="#D55E00", ls="--", lw=1.6, label=f"Fixed Val95 $\\tau_0$={main_tau_fixed:.3f}")

    # Day boundaries and "clean day" labels (Tue, Wed, Thu, Fri)
    day_order = ["Tuesday", "Wednesday", "Thursday", "Friday"]
    short_names = {"Tuesday": "Tue", "Wednesday": "Wed", "Thursday": "Thu", "Friday": "Fri"}
    cum = 0
    for idx_d, day in enumerate(day_order):
        cnt = int((day_test_str == day).sum())
        mid = (cum + cnt / 2.0) / 1e6
        axes[1].text(mid, 0.735, short_names[day], ha="center", va="center", fontsize=10, fontweight="bold", color="#333333")
        cum += cnt
        if idx_d < len(day_order) - 1:
            axes[1].axvline(cum / 1e6, color="gray", ls=":", lw=1.2, alpha=0.85)

    axes[1].set_ylim(0.32, 0.77)
    axes[1].set_title("(b) Adaptive Threshold Trajectory Across Tue–Fri Stream")
    axes[1].set_xlabel("Chronological Test Flows (Millions)")
    axes[1].set_ylabel("Active Decision Threshold $\\tau$")
    axes[1].legend(loc="lower right", frameon=True)

    fig.tight_layout()
    save_figure(fig, "fig5_score_distribution_and_threshold")

    #
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.3, 1.05]})

    df_cls_plot = df_table5.sort_values("TF_AE_Fixed_Rec", ascending=True)
    y_pos = np.arange(len(df_cls_plot))
    bar_colors = ["#0072B2" if v >= 0.70 else ("#E69F00" if v >= 0.40 else "#D55E00") for v in df_cls_plot["TF_AE_Fixed_Rec"]]
    axes[0].barh(y_pos, df_cls_plot["TF_AE_Fixed_Rec"], color=bar_colors, alpha=0.88, edgecolor="black", linewidth=0.4)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([f"{r['Attack_Class']} (n={r['Support']:,})" for _, r in df_cls_plot.iterrows()], fontsize=8.8)
    axes[0].set_xlim(0.0, 1.13)
    axes[0].set_xlabel("Detection Recall (Held-Out Test, Fixed Val95)")
    axes[0].set_title("(a) Per-Class Recall Across All 14 Unseen Attacks")
    for idx_b, v in enumerate(df_cls_plot["TF_AE_Fixed_Rec"]):
        axes[0].text(v + 0.015, idx_b, f"{v:.3f}", va="center", fontsize=8.6)

    abl_labels = [
        "No Attn\n(Hyb)",
        "MSE\n(+Attn)",
        "MSE+MAE\n(+Attn)",
        "Drop 0.0\n(+Attn)",
        "Drop 0.2\n(+Attn)",
        "Proposed\n(d=0.4)",
    ]
    abl_keys = [
        "ablation_no_attn_hybrid",
        "ablation_loss_mse",
        "ablation_loss_mse_mae",
        "ablation_dropout_00",
        "ablation_dropout_02",
        "transformer_ae_hybrid",
    ]
    roc_vals, pr_vals = [], []
    for k in abl_keys:
        _, ts = load_scores(k)
        roc_vals.append(roc_auc_score(y_test_bin, ts))
        pr_vals.append(average_precision_score(y_test_bin, ts))

    x_a = np.arange(len(abl_labels))
    w = 0.36
    axes[1].bar(x_a - w / 2, roc_vals, width=w, color="#0072B2", label="ROC AUC", edgecolor="black", linewidth=0.4)
    axes[1].bar(x_a + w / 2, pr_vals, width=w, color="#009E73", label="PR AUC", edgecolor="black", linewidth=0.4)
    axes[1].set_xticks(x_a)
    axes[1].set_xticklabels(abl_labels, fontsize=8.8)
    axes[1].set_ylim(0.55, 1.09)
    axes[1].set_yticks([0.55, 0.65, 0.75, 0.85, 0.95])
    axes[1].set_ylabel("Area Under Curve")
    axes[1].set_title("(b) Ablation Study Impact")
    axes[1].legend(loc="upper center", ncol=2, frameon=True, fontsize=9.5)
    for i_b in range(len(abl_labels)):
        axes[1].text(x_a[i_b] - w / 2, roc_vals[i_b] + 0.008, f"{roc_vals[i_b]:.3f}", ha="center", va="bottom", fontsize=8.0, rotation=90)
        axes[1].text(x_a[i_b] + w / 2, pr_vals[i_b] + 0.008, f"{pr_vals[i_b]:.3f}", ha="center", va="bottom", fontsize=8.0, rotation=90)

    fig.tight_layout()
    save_figure(fig, "fig6_per_class_and_ablation")
    print("\nCompleted")


if __name__ == "__main__":
    run_evaluation()
