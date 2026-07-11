import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import tensorflow as tf
from tensorflow.keras import models
from sklearn.metrics import mean_squared_error, mean_absolute_error

def evaluate_model(Y_true: np.ndarray, Y_pred: np.ndarray, appliances: list, model_name: str) -> pd.DataFrame:
    """Compute MAE, MSE, and RMSE for each appliance and print results."""
    rows = []
    for i, app in enumerate(appliances):
        mse = mean_squared_error(Y_true[:, i], Y_pred[:, i])
        mae = mean_absolute_error(Y_true[:, i], Y_pred[:, i])
        rmse = np.sqrt(mse)
        rows.append({"Model": model_name, "Appliance": app, "MAE (W)": round(mae, 2), "MSE (W^2)": round(mse, 2), "RMSE (W)": round(rmse, 2)})

    df = pd.DataFrame(rows)
    print(f"\n{'=' * 60}")
    print(model_name)
    print(f"{'=' * 60}")
    print(df.to_string(index=False))
    return df

def plot_predictions(Y_true, Y_pred_dt, Y_pred_cnn, appliances, n_samples=60, sample_start=0, plots_dir=None):
    """Plot predicted time series vs ground truth for an excerpt of the test set."""
    idx = slice(sample_start, sample_start + n_samples)
    fig, axes = plt.subplots(len(appliances), 1, figsize=(14, 3 * len(appliances)), sharex=True)
    fig.suptitle("Prediction vs Ground Truth (test set excerpt)", fontsize=13, fontweight="bold")

    for i, app in enumerate(appliances):
        ax = axes[i]
        ax.plot(Y_true[idx, i], color="green", lw=2, label="Ground Truth", alpha=0.9)
        ax.plot(Y_pred_cnn[idx, i], color="red", lw=1.5, label="1D-CNN", linestyle="--", alpha=0.85)
        ax.plot(Y_pred_dt[idx, i], color="royalblue", lw=1.5, label="Decision Tree", linestyle=":", alpha=0.85)
        ax.set_ylabel("Power (W)", fontsize=8)
        ax.set_title(app.replace("_", " ").title(), fontsize=9)
        ax.legend(fontsize=7, loc="upper right", ncol=3)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Sample index (test set)", fontsize=10)
    plt.tight_layout()

    # Save the figure
    if plots_dir:
        os.makedirs(plots_dir, exist_ok=True)
        fig_path = os.path.join(plots_dir, 'predictions_comparison.png')
        plt.savefig(fig_path, dpi=120, bbox_inches="tight")
    plt.show()

def compute_gradcam(model, window_1d_scaled: np.ndarray, app_idx: int, layer_name: str = "gradcam_activation"):
    """Grad-CAM for a regression head."""
    # Create a sub-model to access the intermediate activations and model output
    sub_model = models.Model(inputs=model.inputs, outputs=[model.get_layer(layer_name).output, model.output])
    inp = window_1d_scaled[np.newaxis, :, np.newaxis].astype(np.float32)

    # Compute gradients of the target output w.r.t. the last conv layer activations
    with tf.GradientTape() as tape:
        activations, preds = sub_model(inp, training=False)
        target_score = preds[:, app_idx]

    grads = tape.gradient(target_score, activations)
    pooled = tf.reduce_mean(grads, axis=[0, 1])

    # Weight the activations by the importance weights
    weighted = activations[0] * pooled
    heatmap = tf.reduce_sum(weighted, axis=-1).numpy()

    # Normalize heatmap
    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() != 0:
        heatmap /= heatmap.max()

    # Upsample to original sequence length
    heatmap_up = np.interp(np.linspace(0, len(heatmap) - 1, window_1d_scaled.shape[0]), np.arange(len(heatmap)), heatmap)
    return heatmap_up

def plot_xai_comparison(sample_idx, app_idx, X_test_raw, X_test_scaled, X_test_ft, Y_test, Y_pred_cnn, Y_pred_dt, appliances, dt_model, cnn_model, feature_names, plots_dir=None):
    """Stacked XAI comparison for one sample and one appliance. Top: Decision Tree sequential decision path (Flowchart representation). Bottom: CNN Grad-CAM heatmap overlaid on the mains time series"""
    app_name = appliances[app_idx].replace("_", " ").title()

    # DT: extract the decision path
    tree = dt_model.tree_
    node_indicator = dt_model.decision_path(X_test_ft[sample_idx : sample_idx + 1])
    node_ids = node_indicator.indices # all nodes visited

    path_features = []
    path_thresholds = []
    path_sample_vals = []
    path_directions = []

    for nid in node_ids:
        if tree.feature[nid] == -2: # skip leaf nodes
            continue
        fidx = tree.feature[nid]
        thresh = tree.threshold[nid]
        sval = float(X_test_ft[sample_idx, fidx])
        direction = "≤" if sval <= thresh else ">"
        path_features.append(feature_names[fidx])
        path_thresholds.append(thresh)
        path_sample_vals.append(sval)
        path_directions.append(direction)

    # Calculate dynamic height based on tree depth to avoid squishing
    n_steps = len(path_features)
    dt_height = max(4, (n_steps + 1) * 1.1)
    cnn_height = 5.0
    total_height = dt_height + cnn_height

    fig, (ax_dt, ax_cnn) = plt.subplots(2, 1, figsize=(12, total_height), gridspec_kw={'height_ratios': [dt_height, cnn_height]})

    fig.suptitle(
        f"XAI Comparison – {app_name} (Test Sample {sample_idx})\n"
        f"Ground Truth = {Y_test[sample_idx, app_idx]:.1f} W  │  "
        f"DT Pred = {Y_pred_dt[sample_idx, app_idx]:.1f} W  │  "
        f"CNN Pred = {Y_pred_cnn[sample_idx, app_idx]:.1f} W",
        fontsize=12, fontweight="bold", y=0.98
    )

    # Top Panel: DT Decision Path (Flowchart representation)
    if path_features:
        ax_dt.set_xlim(0, 1)
        ax_dt.set_ylim(n_steps + 0.5, -0.5) # Inverted y-axis, step 0 at the top
        ax_dt.axis('off')

        for i, (feat, sv, d, th) in enumerate(zip(path_features, path_sample_vals, path_directions, path_thresholds)):
            bg_color = "#d4edda" if d == "≤" else "#f8d7da"
            border_color = "#c3e6cb" if d == "≤" else "#f5c6cb"

            box_text = (f"Step {i+1}: {feat}\n" f"Value: {sv:.3f}  {d}  Threshold: {th:.3f}")

            ax_dt.text(0.5, i, box_text, ha="center", va="center", fontsize=9, fontweight="semibold", bbox=dict(boxstyle="round,pad=0.5", facecolor=bg_color, edgecolor=border_color, lw=1.5))

            if i < n_steps - 1:
                ax_dt.annotate("", xy=(0.5, i + 0.65), xytext=(0.5, i + 0.35), arrowprops=dict(arrowstyle="-|>", color="#7f8c8d", lw=2, mutation_scale=12))

        leaf_idx = n_steps
        ax_dt.annotate("", xy=(0.5, leaf_idx - 0.35), xytext=(0.5, leaf_idx - 1 + 0.35), arrowprops=dict(arrowstyle="-|>", color="#7f8c8d", lw=2, mutation_scale=12))

        leaf_pred = Y_pred_dt[sample_idx, app_idx]
        ax_dt.text(0.5, leaf_idx, f"Terminal Leaf Reached\nPredicted Output: {leaf_pred:.1f} W", ha="center", va="center", fontsize=9.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.6", facecolor="#d1ecf1", edgecolor="#bee5eb", lw=1.5))

        legend_elements = [Patch(facecolor="#d4edda", edgecolor="#c3e6cb", label="Took '≤ threshold' branch"), Patch(facecolor="#f8d7da", edgecolor="#f5c6cb", label="Took '> threshold' branch"), Patch(facecolor="#d1ecf1", edgecolor="#bee5eb", label="Terminal Leaf Node")]
        ax_dt.legend(handles=legend_elements, loc="upper right", fontsize=8.5)
        ax_dt.set_title(f"Decision Tree Path ({n_steps} Splits to Leaf)", fontsize=11, fontweight="bold", pad=10)

    else:
        ax_dt.text(0.5, 0.5, "No internal splits\n(Sample hits root leaf)", ha="center", va="center", transform=ax_dt.transAxes, fontsize=11)
        ax_dt.axis('off')
        ax_dt.set_title("Decision Tree Path", fontsize=11, fontweight="bold")

    # Bottom Panel: CNN Grad-CAM on Mains Signal
    heatmap = compute_gradcam(cnn_model, X_test_scaled[sample_idx], app_idx)
    raw_win = X_test_raw[sample_idx]

    ax_cnn.plot(raw_win, color="#2c3e50", lw=2, label="Aggregate Mains (W)", zorder=3)

    for t in range(len(heatmap)):
        ax_cnn.axvspan(t, t + 1, color="red", alpha=float(heatmap[t]) * 0.6, lw=0)

    sm = plt.cm.ScalarMappable(cmap="Reds", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax_cnn, orientation="vertical", shrink=0.9, pad=0.02)
    cbar.set_label("Grad-CAM Importance Score", fontsize=9)

    ax_cnn.set_xlabel("Time step (× 10 s)", fontsize=9)
    ax_cnn.set_ylabel("Power (W)", fontsize=9)
    ax_cnn.set_title(f"CNN Grad-CAM (Post-BN Activation -> {app_name})", fontsize=11, fontweight="bold")
    ax_cnn.legend(fontsize=9, loc="upper left")
    ax_cnn.grid(True, alpha=0.25)

    plt.tight_layout()

    if plots_dir:
        os.makedirs(plots_dir, exist_ok=True)
        fname = f"xai_comparison_{appliances[app_idx]}.png"
        fig_path = os.path.join(plots_dir, fname)
        plt.savefig(fig_path, dpi=130, bbox_inches="tight")
    plt.show()