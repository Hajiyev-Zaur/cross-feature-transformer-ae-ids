# Cross-Feature Transformer-AE for Unsupervised Real-Time Network Intrusion Detection

Official implementation and reproducibility artifacts for **Cross-Feature Transformer Autoencoder with Adaptive Thresholding for Real-Time Unsupervised Network Intrusion Detection** (*The Journal of Supercomputing*).

## Key Highlights
- **Leakage-Free Day-Based Split (CIC-IDS2017):** Trained and validated only on Monday benign traffic (423,584 training flows; 105,897 validation flows) and evaluated on 2,298,395 held-out Tuesday–Friday flows (1,741,839 benign; 556,556 malicious across 14 unseen attack classes).
- **Single-Flow ($n=1$) Cross-Feature Token Self-Attention:** Compresses each flow into a 32-D bottleneck, reshapes it into $T=8$ feature tokens ($d_{\text{model}}=32$, $h=4$ heads, $d_k=8$, learnable token embeddings), and applies multi-head self-attention across tokens without batch coupling or temporal window assumptions (49,000 parameters, 694.4 KB).
- **Stabilized Hybrid Loss:** Combines $0.5 \cdot \mathcal{L}_{\text{MSE}} + 0.3 \cdot \mathcal{L}_{\text{MAE}} + 0.2 \cdot \mathcal{L}_{\text{Cosine}}$ with $\epsilon = 10^{-8}$ numerical stabilization, signed $\ln(1+|x|)$ compression, and train-only Min-Max $[0,1]$ clipping (bounding $L_2$ anomaly scores to $[0, \sqrt{68} \approx 8.246]$).
- **Adaptive Gated EWMA-MAD Thresholding:** Causal, label-free online threshold calibrated from Monday validation scores that adapts to benign cross-day drift while freezing updates during volumetric attack bursts.

## Repository Structure
- `src/config.py` – Hyperparameters, random seed (`42`), thresholding constants, and portable paths.
- `src/data_pipeline.py` – Data cleaning, constant-feature filtering (10 zero-variance columns dropped; $d=68$ retained), signed $\ln(1+|x|)$ compression, and train-only Min-Max scaling (`scaler.joblib`).
- `src/models.py` – `CrossFeatureTransformerBlock`, hybrid loss, Transformer-AE, Vanilla AE, and VAE architectures.
- `src/train_and_ablate.py` – Training of Transformer-AE, four unsupervised baselines (Vanilla AE, VAE, Isolation Forest, Nyström-SGD OC-SVM), and the four-axis ablation study.
- `src/evaluate.py` – Held-out evaluation tables (baseline comparison, ablation study, per-class recall) and figures (Figures 2–6).
- `src/benchmark_realtime.py` – Single-flow ($n=1$) latency and mini-batch throughput benchmarks on GPU and CPU (Table 9, Figure 7).
- `src/stream_simulator.py` – Held-out Tuesday–Friday CIC-IDS2017 flow stream generator and online adaptive threshold tracker.
- `src/dashboard.py` – Interactive Streamlit SOC monitoring dashboard with top-5 per-feature error attribution (Figures 8–10, Tables 10–11).
- `artifacts/` – Pre-trained `transformer_ae_hybrid.keras`, serialized scaler (`scaler.joblib`), held-out demo samples (`demo_test_samples.csv`), and JSON summaries (`dataset_metadata.json`, `deployment_config.json`, `hardware_benchmark_summary.json`, `training_quick_summary.json`).
- `results/` – Generated paper figures (`results/figures/`) and CSV/LaTeX tables (`results/tables/`).

## Environment & Installation
Experiments were executed on Linux `x86_64` with Python 3.13.16, TensorFlow 2.21.0, and scikit-learn 1.6.1. Install dependencies with:

```bash
pip install -r requirements.txt
```

## Quick Start (Interactive Streamlit SOC Dashboard)
Run the interactive dashboard directly using the pre-trained artifacts included in `artifacts/`:

```bash
streamlit run src/dashboard.py
```

## Full Training & Evaluation Reproduction
Set `CICIDS2017_DIR` to the directory containing the raw CIC-IDS2017 CSV files (`export CICIDS2017_DIR=/path/to/cicids2017` on Linux/macOS, or `$env:CICIDS2017_DIR="C:\path\to\cicids2017"` in PowerShell), then run:

```bash
python src/data_pipeline.py
python src/train_and_ablate.py
python src/evaluate.py
python src/benchmark_realtime.py
```