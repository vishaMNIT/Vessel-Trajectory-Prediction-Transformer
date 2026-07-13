"""
Static "real trajectory vs predicted trajectory" comparison plot.

Unlike Inference.py (single-trajectory Plotly HTML animation opened in a
browser), this script:
  - runs autoregressive generation (Model.generate(), no ground-truth
    leakage - see the notes we've been through on that) on several random
    test-set samples at once
  - saves one PNG grid you can just open and look at, no browser needed
  - labels each subplot with its own haversine error in nm, so you get a
    feel for the spread (not just a single averaged number like Evaluate.py)

Run this any time after Training.py has produced a checkpoint.
"""
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from VesselModel import Model
from SeriesToSupervised import series_to_supervised
from Losses import inverse_transform_and_haversine as haversine_error
from FetchInput import fetchData1
from MiscFunctions import load_config, load_scaler

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_SAMPLES_TO_PLOT = 6
OUTPUT_IMAGE_PATH = "trajectory_comparison.png"
SEED = 30


def inverse_scale_latlon(scaler, latlon):
    """latlon: (..., 2) array/tensor of scaled [LON, LAT] -> real degrees."""
    latlon = np.asarray(latlon)
    return latlon * scaler.scale_[:2] + scaler.mean_[:2]


def plot_comparison():
    inpipeline_config = load_config("./config_files/inpipeline_config.json")
    train_config = load_config("./config_files/train_config.json")
    inference_config = load_config("./config_files/inference_config.json")

    IN_STEPS = inpipeline_config['IN_STEPS']
    OUT_STEPS = inpipeline_config['OUT_STEPS']
    IN_FEATURES = inpipeline_config['IN_FEATURES']
    OUT_FEATURES = inpipeline_config['OUT_FEATURES']
    NUM_CLASSES = inpipeline_config['NUM_CLASSES']

    input_embedding_size = train_config["input_embedding_size"]
    feed_forward_size = train_config["feed_forward_size"]
    num_encoder_layers = train_config["num_encoder_layers"]
    num_decoder_layers = train_config["num_decoder_layers"]
    input_sequence_length = train_config["input_sequence_length"]
    output_sequence_length = train_config["output_sequence_length"]
    num_heads = train_config["num_heads"]

    # Prefer the checkpoint Training.py just produced; fall back to whatever
    # inference_config points at if that file doesn't exist yet.
    import os
    model_path = train_config.get("MODEL_TO_SAVE_FILE_NAME", "")
    if not model_path or not os.path.exists(model_path):
        model_path = inference_config['MODEL_TO_LOAD_FILE_NAME']
    print(f"Loading model from: {model_path}")

    print("Loading test data...")
    test_data_values, starting_indices_test = fetchData1("./output_split/test/")

    scaler = load_scaler()
    scaled_first_4 = scaler.transform(test_data_values[:, :4])
    scaled_test = np.hstack((scaled_first_4, test_data_values[:, 4:]))

    reframed_test = series_to_supervised(scaled_test, starting_indices_test, IN_STEPS, OUT_STEPS)
    X_test = reframed_test.values[:, :len(IN_FEATURES) * IN_STEPS]
    y_test = reframed_test.values[:, len(IN_FEATURES) * IN_STEPS:]
    y_test = y_test.reshape(-1, OUT_STEPS, len(IN_FEATURES))[:, :, :len(OUT_FEATURES)].reshape(-1, OUT_STEPS * len(OUT_FEATURES))

    X_test = X_test.reshape(X_test.shape[0], IN_STEPS, len(IN_FEATURES))[:, :, :4]
    y_test = y_test.reshape(y_test.shape[0], OUT_STEPS, len(OUT_FEATURES))
    y_test = np.concatenate([y_test[:, :, :2], y_test[:, :, 4:5]], axis=-1)

    model = Model(
        input_dim=4,
        output_dim=2,
        d_model=input_embedding_size,
        num_classes=NUM_CLASSES,
        feed_forward_dimension=feed_forward_size,
        input_sequence_length=input_sequence_length,
        output_sequence_length=output_sequence_length,
        batch_size=1,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
        num_heads=num_heads,
    ).to(device)

    loaded_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(loaded_dict["transformer"])
    model.eval()

    rng = np.random.default_rng(SEED)
    sample_indices = rng.choice(X_test.shape[0], size=min(NUM_SAMPLES_TO_PLOT, X_test.shape[0]), replace=False)

    ncols = 3
    nrows = int(np.ceil(len(sample_indices) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax_idx, sample_idx in enumerate(sample_indices):
        encoder_input = torch.tensor(X_test[sample_idx:sample_idx + 1], dtype=torch.float32, device=device)
        true_target = torch.tensor(y_test[sample_idx:sample_idx + 1], dtype=torch.float32, device=device)

        with torch.no_grad():
            _, predicted = model.generate(encoder_input, out_steps=OUT_STEPS)

        err = haversine_error(scaler, predicted, true_target[:, :, :2]).item()

        history_latlon = inverse_scale_latlon(scaler, X_test[sample_idx, :, :2])
        true_future_latlon = inverse_scale_latlon(scaler, y_test[sample_idx, :, :2])
        pred_future_latlon = inverse_scale_latlon(scaler, predicted[0].cpu().numpy())

        ax = axes[ax_idx]
        ax.plot(history_latlon[:, 0], history_latlon[:, 1], 'k.-', label='History (input)')
        ax.plot(true_future_latlon[:, 0], true_future_latlon[:, 1], 'b.-', label='Ground truth future')
        ax.plot(pred_future_latlon[:, 0], pred_future_latlon[:, 1], 'r.-', label='Predicted future')
        # mark the handoff point clearly
        ax.plot(history_latlon[-1, 0], history_latlon[-1, 1], 'ko', markersize=8)

        ax.set_title(f"sample #{sample_idx} - mean haversine error: {err:.2f} nm")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    for ax_idx in range(len(sample_indices), len(axes)):
        axes[ax_idx].axis("off")

    fig.suptitle("Real vs. predicted trajectory (autoregressive, no ground-truth leakage)", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUTPUT_IMAGE_PATH, dpi=150)
    print(f"Saved comparison plot to {OUTPUT_IMAGE_PATH}")


if __name__ == '__main__':
    plot_comparison()
