import os
import sys
import json
import time
import platform
import subprocess
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

import config
from data_pipeline import signed_log1p
from models import CrossFeatureTransformerBlock, SamplingAndKLLayer, HybridLoss

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_keras_model(name: str):
    path = os.path.join(config.ARTIFACTS_DIR, "models", f"{name}.keras")
    model = tf.keras.models.load_model(
        path,
        custom_objects={
            "CrossFeatureTransformerBlock": CrossFeatureTransformerBlock,
            "SamplingAndKLLayer": SamplingAndKLLayer,
            "HybridLoss": HybridLoss,
        },
    )
    size_kb = os.path.getsize(path) / 1024.0
    return model, size_kb


def measure_device_benchmarks(device_label: str):
    scaler = joblib.load(os.path.join(config.ARTIFACTS_DIR, "scaler.joblib"))
    demo_df = pd.read_csv(os.path.join(config.ARTIFACTS_DIR, "demo_test_samples.csv"))
    feature_cols = [c for c in demo_df.columns if c not in ("Label", "Day")]
    X_raw_pool = demo_df[feature_cols].values.astype(np.float32)

    X_test_sample = np.load(os.path.join(config.PROCESSED_DIR, "X_test.npy"))[:4096]
    with open(os.path.join(config.ARTIFACTS_DIR, "deployment_config.json")) as f:
        tau = float(json.load(f)["fixed_threshold_val95"])

    models_to_bench = [
        ("transformer_ae_hybrid", "Transformer-AE (Proposed)"),
        ("vanilla_ae", "Vanilla AE"),
        ("vae", "VAE"),
    ]

    summary_rows, throughput_curves, e2e_latencies_ms = [], {}, {}

    for key, label in models_to_bench:
        model, size_kb = load_keras_model(key)
        params = int(model.count_params())

        @tf.function(reduce_retracing=True)
        def infer_fn(x_tensor):
            return model(x_tensor, training=False)

        _ = infer_fn(tf.constant(X_test_sample[:1], dtype=tf.float32)).numpy()
        for bs in [32, 128, 512, 2048]:
            _ = infer_fn(tf.constant(X_test_sample[:bs], dtype=tf.float32)).numpy()

        n_single = 500
        model_lats = np.empty(n_single, dtype=np.float64)
        for i in range(n_single):
            x1 = tf.constant(X_test_sample[i : i + 1], dtype=tf.float32)
            t0 = time.perf_counter()
            recon = infer_fn(x1).numpy()
            _ = np.linalg.norm(X_test_sample[i : i + 1] - recon)
            model_lats[i] = (time.perf_counter() - t0) * 1000.0

        e2e_lats = np.empty(n_single, dtype=np.float64)
        n_pool = len(X_raw_pool)
        for i in range(n_single):
            raw_row = X_raw_pool[i % n_pool : (i % n_pool) + 1]
            t0 = time.perf_counter()
            x_log = signed_log1p(raw_row)
            x_sc = np.clip(scaler.transform(x_log), 0.0, 1.0).astype(np.float32)
            recon = infer_fn(tf.constant(x_sc, dtype=tf.float32)).numpy()
            score = float(np.linalg.norm(x_sc - recon))
            _ = score > tau
            e2e_lats[i] = (time.perf_counter() - t0) * 1000.0

        if key == "transformer_ae_hybrid":
            e2e_latencies_ms[device_label] = e2e_lats.tolist()

        batch_sizes = [1, 32, 128, 512, 2048]
        tp_map = {}
        for bs in batch_sizes:
            x_b = tf.constant(X_test_sample[:bs], dtype=tf.float32)
            n_reps = 200 if bs <= 32 else 100
            t0 = time.perf_counter()
            for _ in range(n_reps):
                recon = infer_fn(x_b).numpy()
                _ = np.linalg.norm(X_test_sample[:bs] - recon, axis=1)
            elapsed = time.perf_counter() - t0
            tp_map[bs] = (bs * n_reps) / elapsed

        throughput_curves[f"{key}_{device_label}"] = tp_map

        summary_rows.append({
            "Model": label,
            "Device": device_label,
            "Params": params,
            "Disk_KB": round(size_kb, 1),
            "Infer_Mean_ms": round(float(np.mean(model_lats)), 3),
            "E2E_Mean_ms": round(float(np.mean(e2e_lats)), 3),
            "E2E_P95_ms": round(float(np.percentile(e2e_lats, 95)), 3),
            "E2E_P99_ms": round(float(np.percentile(e2e_lats, 99)), 3),
            "TP_B1_fps": int(round(tp_map[1])),
            "TP_B512_fps": int(round(tp_map[512])),
            "TP_B2048_fps": int(round(tp_map[2048])),
        })

        del model
        tf.keras.backend.clear_session()

    return summary_rows, throughput_curves, e2e_latencies_ms


def run_all_benchmarks():
    if "--cpu-worker" in sys.argv:
        rows, tp, lats = measure_device_benchmarks("CPU")
        out_p = os.path.join(config.ARTIFACTS_DIR, "bench_cpu_tmp.json")
        with open(out_p, "w") as f:
            json.dump({"rows": rows, "tp": tp, "lats": lats}, f)
        return

    print("=" * 78)
    print("Real time benchmark")
    print("=" * 78)

    gpus = tf.config.list_physical_devices("GPU")
    all_rows, all_tp, all_lats = [], {}, {}

    if len(gpus) > 0:
        r_gpu, tp_gpu, lat_gpu = measure_device_benchmarks("GPU")
        all_rows.extend(r_gpu)
        all_tp.update(tp_gpu)
        all_lats.update(lat_gpu)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TF_CPP_MIN_LOG_LEVEL"] = "3"
    subprocess.run([sys.executable, os.path.abspath(__file__), "--cpu-worker"], env=env, check=True)

    cpu_tmp = os.path.join(config.ARTIFACTS_DIR, "bench_cpu_tmp.json")
    with open(cpu_tmp, "r") as f:
        cpu_data = json.load(f)
    os.remove(cpu_tmp)

    all_rows.extend(cpu_data["rows"])
    for k, v in cpu_data["tp"].items():
        all_tp[k] = {int(bk): float(bv) for bk, bv in v.items()}
    all_lats.update(cpu_data["lats"])

    df_t6 = pd.DataFrame(all_rows)
    df_t6.to_csv(os.path.join(config.TABLES_DIR, "table6_realtime_benchmark.csv"), index=False)
    latex_str = df_t6.to_latex(
        index=False,
        escape=True,
        caption="Real-time single-flow latency (ms) and mini-batch throughput (flows/s) benchmark on GPU and CPU.",
        label="tab:realtime",
        position="htbp",
    )
    with open(os.path.join(config.TABLES_DIR, "table6_realtime_benchmark.tex"), "w") as f:
        f.write(latex_str)

    hw_info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "tensorflow_version": tf.__version__,
        "num_gpus": len(gpus),
    }
    with open(os.path.join(config.ARTIFACTS_DIR, "hardware_benchmark_summary.json"), "w") as f:
        json.dump({"hardware": hw_info, "benchmark_rows": all_rows}, f, indent=2)

    print(df_t6.to_string(index=False))

    #
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7))
    batch_sizes = [1, 32, 128, 512, 2048]
    x_pos = np.arange(len(batch_sizes))

    styles = [
        ("transformer_ae_hybrid_GPU", "Transformer-AE (GPU)", "#0072B2", "o", "-"),
        ("vanilla_ae_GPU", "Vanilla AE (GPU)", "#009E73", "s", "--"),
        ("vae_GPU", "VAE (GPU)", "#D55E00", "^", ":"),
        ("transformer_ae_hybrid_CPU", "Transformer-AE (CPU)", "#56B4E9", "o", "-."),
        ("vanilla_ae_CPU", "Vanilla AE (CPU)", "#CC79A7", "s", ":"),
    ]
    for key, lbl, col, mk, ls in styles:
        if key in all_tp:
            vals = [all_tp[key][b] for b in batch_sizes]
            axes[0].plot(x_pos, vals, label=lbl, color=col, marker=mk, ls=ls, lw=2.0, markersize=6)

    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([str(b) for b in batch_sizes])
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Mini-Batch Size (Flows)")
    axes[0].set_ylabel("Throughput (Flows / Second, Log Scale)")
    axes[0].set_title("(a) Inference Throughput Scaling")
    axes[0].legend(loc="lower right", frameon=True, fontsize=9)

    box_data, box_labels, box_colors = [], [], []
    if "GPU" in all_lats:
        box_data.append(np.asarray(all_lats["GPU"], dtype=np.float64))
        box_labels.append("Transformer-AE\n(GPU, n=1)")
        box_colors.append("#0072B2")
    if "CPU" in all_lats:
        box_data.append(np.asarray(all_lats["CPU"], dtype=np.float64))
        box_labels.append("Transformer-AE\n(CPU, n=1)")
        box_colors.append("#56B4E9")

    try:
        bp = axes[1].boxplot(box_data, tick_labels=box_labels, patch_artist=True, showfliers=False, widths=0.42)
    except TypeError:
        bp = axes[1].boxplot(box_data, labels=box_labels, patch_artist=True, showfliers=False, widths=0.42)

    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(2.0)

    whisker_tops, whisker_bots = [], []
    for i_d, arr in enumerate(box_data):
        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        iqr = q3 - q1
        top_w = float(np.max(arr[arr <= q3 + 1.5 * iqr]))
        bot_w = float(np.min(arr[arr >= q1 - 1.5 * iqr]))
        p95 = float(np.percentile(arr, 95))
        whisker_tops.append(top_w)
        whisker_bots.append(bot_w)
        axes[1].text(
            i_d + 1,
            top_w + 0.08,
            f"Med: {med:.2f} ms\nP95: {p95:.2f} ms",
            ha="center",
            va="bottom",
            fontsize=9.2,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CCCCCC", alpha=0.9),
        )

    y_min = max(0.0, min(whisker_bots) - 0.18)
    y_max = max(whisker_tops) + 0.52
    axes[1].set_ylim(y_min, y_max)
    axes[1].set_ylabel("End-to-End Single-Flow Latency (ms)")
    axes[1].set_title("(b) Single-Flow End-to-End Latency (Preproc + Infer + Score)")

    fig.tight_layout()
    png_p = os.path.join(config.FIGURES_DIR, "fig7_realtime_benchmark.png")
    pdf_p = os.path.join(config.FIGURES_DIR, "fig7_realtime_benchmark.pdf")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_p, bbox_inches="tight")
    plt.close(fig)
    print("\nCompleted")


if __name__ == "__main__":
    run_all_benchmarks()
