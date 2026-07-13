"""
Aggregate test-set evaluation.

Unlike Inference.py (which visualizes a single trajectory), this script
loops over the ENTIRE held-out test set (output_split/test/) and reports:
  - mean haversine error in nautical miles, per output step and overall
  - trajectory-classification accuracy

Run this after Training.py to get one trustworthy number you can compare
across model versions / architectures. Before this script existed, there
was no code path in the repo that computed an aggregate metric over the
test set at all.
"""
import numpy as np
import torch
import torch.nn as nn

from VesselModel import Model
from SeriesToSupervised import series_to_supervised
from Losses import inverse_transform_and_haversine as haversine_error
from FetchInput import fetchData1
from MiscFunctions import load_config, get_data_loader, load_scaler

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate():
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
    batch_size = train_config["batch_size"]
    num_encoder_layers = train_config["num_encoder_layers"]
    num_decoder_layers = train_config["num_decoder_layers"]
    input_sequence_length = train_config["input_sequence_length"]
    output_sequence_length = train_config["output_sequence_length"]
    num_heads = train_config["num_heads"]

    MODEL_TO_LOAD_FILE_NAME = inference_config['MODEL_TO_LOAD_FILE_NAME']

    print("device =>", device)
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

    print(f"Test samples: {X_test.shape[0]}")
    test_loader = get_data_loader(X_test, y_test, batch_size)

    model = Model(
        input_dim=4,
        output_dim=2,
        d_model=input_embedding_size,
        num_classes=NUM_CLASSES,
        feed_forward_dimension=feed_forward_size,
        input_sequence_length=input_sequence_length,
        output_sequence_length=output_sequence_length,
        batch_size=batch_size,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
        num_heads=num_heads,
    ).to(device)

    loaded_dict = torch.load(MODEL_TO_LOAD_FILE_NAME, map_location=device)
    model.load_state_dict(loaded_dict["transformer"])
    model.eval()

    softmax = nn.Softmax(dim=-1)

    per_step_errors = [[] for _ in range(OUT_STEPS)]
    correct, total = 0, 0

    with torch.no_grad():
        for encoder_input, target in test_loader:
            encoder_input = encoder_input.float().to(device)
            target = target.float().to(device)

            # IMPORTANT: autoregressive generation, not teacher forcing.
            # Real deployment never has the true future lat/lon to feed the
            # decoder - it only has its own previous predictions. Using
            # model(...) with the true target as decoder input here (as an
            # earlier version of this script did) would silently leak the
            # answer and report an artificially good error.
            logits, output = model.generate(encoder_input, out_steps=OUT_STEPS)
            classify_target = target[:, 0, 2:].long().reshape(-1)

            # per-step haversine error (nm), not reduced to a single mean,
            # so we can see whether error grows with prediction horizon
            true_latlon = target[:, :, :2]
            for step in range(OUT_STEPS):
                step_err = haversine_error(
                    scaler,
                    output[:, step:step + 1, :],
                    true_latlon[:, step:step + 1, :],
                )
                per_step_errors[step].append(step_err.item())

            preds = softmax(logits).argmax(dim=-1)
            correct += (preds == classify_target).sum().item()
            total += classify_target.numel()

    print("\n=== Test-set results ===")
    for step in range(OUT_STEPS):
        mean_err = float(np.mean(per_step_errors[step]))
        print(f"  step t+{step+1}: mean haversine error = {mean_err:.3f} nm")

    overall_mean = float(np.mean([e for step_list in per_step_errors for e in step_list]))
    print(f"\nOverall mean haversine error: {overall_mean:.3f} nm")
    print(f"Classification accuracy: {correct/total*100:.2f}% ({correct}/{total})")


if __name__ == '__main__':
    evaluate()
