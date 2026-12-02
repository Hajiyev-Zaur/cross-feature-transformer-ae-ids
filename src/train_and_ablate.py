import os
import gc
import json
import time
import random
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.ensemble import IsolationForest
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

import config
from models import (
    build_autoencoder,
    build_vae,
    HybridLoss,
    CrossFeatureTransformerBlock,
    SamplingAndKLLayer,
)


def set_seeds(seed=config.RANDOM_SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def configure_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    print(f"Number of active GPUs: {len(gpus)}")


def compute_l2_scores(model, X, batch_size=4096):
    n = len(X)
    scores = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x_batch = X[start:end]
        recon = model.predict_on_batch(x_batch)
        if hasattr(recon, "numpy"):
            recon = recon.numpy()
        scores[start:end] = np.linalg.norm(x_batch - recon, axis=1)
    return scores


def quick_report(name, val_scores, test_scores, y_test_bin, elapsed_sec):
    tau = float(np.quantile(val_scores, config.VAL_THRESHOLD_QUANTILE))
    y_pred = (test_scores > tau).astype(np.int32)
    roc = float(roc_auc_score(y_test_bin, test_scores))
    pr = float(average_precision_score(y_test_bin, test_scores))
    f1 = float(f1_score(y_test_bin, y_pred, zero_division=0))
    print(
        f"  [{name:25s}] Süre: {elapsed_sec:6.1f}s | tau(val95): {tau:.4f} | "
        f"ROC AUC: {roc:.3f} | PR AUC: {pr:.3f} | F1: {f1:.3f}"
    )
    return {"tau_val95": tau, "roc_auc": roc, "pr_auc": pr, "f1_val95": f1, "train_sec": elapsed_sec}


def save_hyperparameter_table(input_dim: int, total_params: int, trainable_params: int):
    rows = [
        ("Preprocessing", "Signed log1p + Min-Max Scaling [0, 1] (fit on Train only) + [0, 1] clipping"),
        ("Input Dimension (after removing 10 constant features)", str(input_dim)),
        ("Encoder Dense Layers", f"{config.ENCODER_DIMS[0]} -> {config.ENCODER_DIMS[1]} (ReLU, He Normal, BatchNorm, Dropout={config.DROPOUT_RATE})"),
        ("Bottleneck Layer", f"{config.LATENT_DIM} (Swish, He Normal)"),
        ("Cross-Feature Transformer Block", f"T={config.NUM_TOKENS} tokens, d_model={config.TOKEN_MODEL_DIM}, heads={config.NUM_HEADS}, FFN={config.FF_DIM} (GELU), Residual + LayerNorm"),
        ("Decoder Dense Layers", f"{config.DECODER_DIMS[0]} -> {config.DECODER_DIMS[1]} (ReLU, He Normal, BatchNorm, Dropout={config.DROPOUT_RATE})"),
        ("Output Layer", f"{input_dim} (Sigmoid, Glorot/Xavier Uniform)"),
        ("Parameters (Total / Trainable)", f"{total_params:,} / {trainable_params:,}"),
        ("Dropout Rate (Encoder/Decoder | Attention/FFN)", f"{config.DROPOUT_RATE} (ablation: 0.0, 0.2) | {config.ATTN_DROPOUT}"),
        ("Hybrid Loss Weights (lambda_1, lambda_2, lambda_3)", f"({config.LAMBDA_MSE}, {config.LAMBDA_MAE}, {config.LAMBDA_COSINE}), eps={config.COSINE_EPS}"),
        ("Optimizer & Initial Learning Rate", f"Adam (beta1=0.9, beta2=0.999), lr={config.LEARNING_RATE}"),
        ("LR Schedule & Early Stopping", f"ReduceLROnPlateau(factor=0.5, patience=4) | EarlyStopping(val_loss, patience={config.EARLY_STOPPING_PATIENCE})"),
        ("Batch Size & Max Epochs", f"{config.BATCH_SIZE} | {config.MAX_EPOCHS}"),
        ("Unsupervised Threshold Calibration", f"Validation normal {int(config.VAL_THRESHOLD_QUANTILE*100)}th quantile + Adaptive Gated EWMA-MAD (alpha={config.ADAPTIVE_ALPHA}, block={config.ADAPTIVE_BLOCK_SIZE}, gate={config.ADAPTIVE_MIN_BENIGN_FRAC})"),
        ("Random Seed", str(config.RANDOM_SEED)),
    ]
    df = pd.DataFrame(rows, columns=["Hyperparameter / Component", "Value"])
    df.to_csv(os.path.join(config.TABLES_DIR, "table2_hyperparameters.csv"), index=False)


def verify_model_serialization(model, model_path, X_sample):
    orig_pred = model.predict_on_batch(X_sample)
    if hasattr(orig_pred, "numpy"):
        orig_pred = orig_pred.numpy()
    reloaded = tf.keras.models.load_model(
        model_path,
        custom_objects={
            "CrossFeatureTransformerBlock": CrossFeatureTransformerBlock,
            "SamplingAndKLLayer": SamplingAndKLLayer,
            "HybridLoss": HybridLoss,
        },
    )
    rel_pred = reloaded.predict_on_batch(X_sample)
    if hasattr(rel_pred, "numpy"):
        rel_pred = rel_pred.numpy()
    max_diff = float(np.max(np.abs(orig_pred - rel_pred)))
    assert max_diff < 1e-5, f"Model reload prediction mismatch too large: {max_diff}"
    print(f"  [Verification OK] .keras reload max prediction diff = {max_diff:.2e}")
    del reloaded


def train_keras_experiment(
    exp_name,
    model_builder,
    loss_fn,
    X_train,
    X_val,
    X_test,
    y_test_bin,
    models_dir,
    histories_dir,
    scores_dir,
):
    score_test_path = os.path.join(scores_dir, f"{exp_name}_test_scores.npy")
    score_val_path = os.path.join(scores_dir, f"{exp_name}_val_scores.npy")
    model_path = os.path.join(models_dir, f"{exp_name}.keras")
    hist_path = os.path.join(histories_dir, f"{exp_name}_history.json")

    if os.path.exists(score_test_path) and os.path.exists(score_val_path) and os.path.exists(model_path):
        print(f"  [SKIPPED - Already trained] {exp_name}")
        saved_sec, saved_epochs, saved_total, saved_train = 0.0, None, 49000, 48232
        if os.path.exists(hist_path):
            with open(hist_path, "r") as f:
                h = json.load(f)
            saved_sec = float(h.get("train_sec", 0.0))
            saved_epochs = h.get("epochs_ran")
            saved_total = int(h.get("total_params", saved_total))
            saved_train = int(h.get("trainable_params", saved_train))
        if exp_name == "transformer_ae_hybrid":
            save_hyperparameter_table(X_train.shape[1], saved_total, saved_train)
            #check
            loaded = tf.keras.models.load_model(
                model_path,
                custom_objects={
                    "CrossFeatureTransformerBlock": CrossFeatureTransformerBlock,
                    "SamplingAndKLLayer": SamplingAndKLLayer,
                    "HybridLoss": HybridLoss,
                },
            )
            _ = loaded.predict_on_batch(X_val[:8])
            print(f"  [Verification OK] Main model ({exp_name}.keras) loaded successfully (Parameters: {loaded.count_params():,})")
            del loaded
            tf.keras.backend.clear_session()
        summary = quick_report(exp_name, np.load(score_val_path), np.load(score_test_path), y_test_bin, saved_sec)
        summary["epochs_ran"] = saved_epochs
        summary["total_params"] = saved_total
        return summary

    tf.keras.backend.clear_session()
    gc.collect()
    set_seeds(config.RANDOM_SEED)

    model = model_builder()
    model.compile(optimizer=Adam(learning_rate=config.LEARNING_RATE), loss=loss_fn)

    total_params = int(model.count_params())
    trainable_params = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))

    if exp_name == "transformer_ae_hybrid":
        save_hyperparameter_table(X_train.shape[1], total_params, trainable_params)
        model.summary()

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train, X_train))
        .shuffle(buffer_size=50000, seed=config.RANDOM_SEED, reshuffle_each_iteration=True)
        .batch(config.BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((X_val, X_val))
        .batch(config.BATCH_SIZE * 2)
        .prefetch(tf.data.AUTOTUNE)
    )

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=0,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-5,
            verbose=0,
        ),
    ]

    print(f"\n>>> Training: {exp_name} (Total parameters: {total_params:,}, Dropout: {config.DROPOUT_RATE})")
    t0 = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.MAX_EPOCHS,
        callbacks=callbacks,
        verbose=2,
    )
    elapsed = time.time() - t0

    model.save(model_path)
    if exp_name == "transformer_ae_hybrid":
        verify_model_serialization(model, model_path, X_val[:16])

    hist_clean = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    hist_clean["epochs_ran"] = len(hist_clean["loss"])
    hist_clean["train_sec"] = elapsed
    hist_clean["total_params"] = total_params
    hist_clean["trainable_params"] = trainable_params
    with open(hist_path, "w") as f:
        json.dump(hist_clean, f, indent=2)

    val_scores = compute_l2_scores(model, X_val)
    test_scores = compute_l2_scores(model, X_test)
    np.save(score_val_path, val_scores)
    np.save(score_test_path, test_scores)

    summary = quick_report(exp_name, val_scores, test_scores, y_test_bin, elapsed)
    summary["epochs_ran"] = hist_clean["epochs_ran"]
    summary["total_params"] = total_params

    del model, train_ds, val_ds
    tf.keras.backend.clear_session()
    gc.collect()
    return summary


def train_classical_baselines(X_train, X_val, X_test, y_test_bin, models_dir, scores_dir):
    results = {}

    for name in ["isolation_forest", "ocsvm"]:
        val_p = os.path.join(scores_dir, f"{name}_val_scores.npy")
        test_p = os.path.join(scores_dir, f"{name}_test_scores.npy")
        mod_p = os.path.join(models_dir, f"{name}.joblib")
        if os.path.exists(val_p) and os.path.exists(test_p):
            results[name] = quick_report(name, np.load(val_p), np.load(test_p), y_test_bin, 0.0)
            continue

        print(f"\n>>> training: {name}")
        t0 = time.time()
        if name == "isolation_forest":
            clf = IsolationForest(
                n_estimators=200,
                max_samples=256,
                contamination="auto",
                random_state=config.RANDOM_SEED,
                n_jobs=-1,
            )
        else:
            clf = Pipeline(
                [
                    ("nystroem", Nystroem(kernel="rbf", n_components=500, random_state=config.RANDOM_SEED)),
                    ("sgd_ocsvm", SGDOneClassSVM(nu=0.05, max_iter=1000, tol=1e-3, random_state=config.RANDOM_SEED)),
                ]
            )
        clf.fit(X_train)
        elapsed = time.time() - t0
        joblib.dump(clf, mod_p)
        val_s = (-clf.decision_function(X_val)).astype(np.float32)
        test_s = (-clf.decision_function(X_test)).astype(np.float32)
        np.save(val_p, val_s)
        np.save(test_p, test_s)
        results[name] = quick_report(name, val_s, test_s, y_test_bin, elapsed)
        del clf
        gc.collect()

    return results


def run_all_experiments():

    configure_gpu()
    set_seeds(config.RANDOM_SEED)

    models_dir = os.path.join(config.ARTIFACTS_DIR, "models")
    histories_dir = os.path.join(config.ARTIFACTS_DIR, "histories")
    scores_dir = os.path.join(config.ARTIFACTS_DIR, "scores")
    for d in [models_dir, histories_dir, scores_dir]:
        os.makedirs(d, exist_ok=True)

    X_train = np.load(os.path.join(config.PROCESSED_DIR, "X_train.npy"))
    X_val = np.load(os.path.join(config.PROCESSED_DIR, "X_val.npy"))
    X_test = np.load(os.path.join(config.PROCESSED_DIR, "X_test.npy"))
    y_test_bin = np.load(os.path.join(config.PROCESSED_DIR, "y_test_bin.npy"))
    input_dim = X_train.shape[1]

    print(f"Yüklendi -> X_train: {X_train.shape} | X_val: {X_val.shape} | X_test: {X_test.shape}")

    dl_experiments = [
        # 1. proposed main model (Transformer + Hybrid Loss + Dropout 0.4)
        (
            "transformer_ae_hybrid",
            lambda: build_autoencoder(input_dim, use_transformer=True, dropout_rate=config.DROPOUT_RATE, name="transformer_ae_hybrid"),
            HybridLoss(config.LAMBDA_MSE, config.LAMBDA_MAE, config.LAMBDA_COSINE, config.COSINE_EPS),
        ),
        # 2. Deep learning baselines (same capacity and dropout=0.4)
        (
            "vanilla_ae",
            lambda: build_autoencoder(input_dim, use_transformer=False, dropout_rate=config.DROPOUT_RATE, name="vanilla_ae"),
            HybridLoss(1.0, 0.0, 0.0, config.COSINE_EPS, name="mse_only"),
        ),
        (
            "vae",
            lambda: build_vae(input_dim, dropout_rate=config.DROPOUT_RATE, beta=1e-4),
            HybridLoss(1.0, 0.0, 0.0, config.COSINE_EPS, name="vae_mse"),
        ),
        # 3. Architectural Ablation (No Transformer, identical Hybrid Loss & dropout=0.4)
        (
            "ablation_no_attn_hybrid",
            lambda: build_autoencoder(input_dim, use_transformer=False, dropout_rate=config.DROPOUT_RATE, name="ablation_no_attn_hybrid"),
            HybridLoss(config.LAMBDA_MSE, config.LAMBDA_MAE, config.LAMBDA_COSINE, config.COSINE_EPS),
        ),
        # 4. Loss Function Ablation (With Transformer & dropout=0.4)
        (
            "ablation_loss_mse",
            lambda: build_autoencoder(input_dim, use_transformer=True, dropout_rate=config.DROPOUT_RATE, name="ablation_loss_mse"),
            HybridLoss(1.0, 0.0, 0.0, config.COSINE_EPS, name="loss_mse"),
        ),
        (
            "ablation_loss_mae",
            lambda: build_autoencoder(input_dim, use_transformer=True, dropout_rate=config.DROPOUT_RATE, name="ablation_loss_mae"),
            HybridLoss(0.0, 1.0, 0.0, config.COSINE_EPS, name="loss_mae"),
        ),
        (
            "ablation_loss_mse_mae",
            lambda: build_autoencoder(input_dim, use_transformer=True, dropout_rate=config.DROPOUT_RATE, name="ablation_loss_mse_mae"),
            HybridLoss(0.5, 0.5, 0.0, config.COSINE_EPS, name="loss_mse_mae"),
        ),
        # 5. Dropout Ablation (0.4 is the main model; 0.0 and 0.2 evaluated)
        (
            "ablation_dropout_00",
            lambda: build_autoencoder(input_dim, use_transformer=True, dropout_rate=0.0, name="ablation_dropout_00"),
            HybridLoss(config.LAMBDA_MSE, config.LAMBDA_MAE, config.LAMBDA_COSINE, config.COSINE_EPS),
        ),
        (
            "ablation_dropout_02",
            lambda: build_autoencoder(input_dim, use_transformer=True, dropout_rate=0.2, name="ablation_dropout_02"),
            HybridLoss(config.LAMBDA_MSE, config.LAMBDA_MAE, config.LAMBDA_COSINE, config.COSINE_EPS),
        ),
    ]

    all_summaries = {}
    for exp_name, builder, loss_fn in dl_experiments:
        all_summaries[exp_name] = train_keras_experiment(
            exp_name, builder, loss_fn, X_train, X_val, X_test, y_test_bin,
            models_dir, histories_dir, scores_dir
        )

    classical_summaries = train_classical_baselines(
        X_train, X_val, X_test, y_test_bin, models_dir, scores_dir
    )
    all_summaries.update(classical_summaries)

    summary_path = os.path.join(config.ARTIFACTS_DIR, "training_quick_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_summaries, f, indent=2)

    df_sum = pd.DataFrame.from_dict(all_summaries, orient="index")
    print(df_sum[["roc_auc", "pr_auc", "f1_val95", "tau_val95", "train_sec"]].round(3).to_string())
    print("\nCompleted")


if __name__ == "__main__":
    run_all_experiments()
