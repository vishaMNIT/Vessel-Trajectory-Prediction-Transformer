import json
import joblib
import torch
from torch.utils.data import DataLoader, TensorDataset

# Load environment variables
def load_config(file_path):
    with open(file_path, 'r') as f:
        return json.load(f)

def get_data_loader(X, y, batch_size):
    # NOTE: previously this built a plain Python list of ~1M individual
    # (numpy array, numpy array) tuples and handed it to DataLoader with
    # num_workers=10. Since X/y already fit fully in memory, that forced
    # every one of the 10 worker processes to separately pickle/reconstruct
    # a copy of the whole dataset - ~10x the RAM footprint plus heavy CPU
    # contention between workers. That's almost certainly why training
    # would appear to hang / make the whole laptop sluggish without ever
    # finishing an epoch. A TensorDataset with num_workers=0 keeps a single
    # in-memory copy and needs no subprocesses at all.
    train_dataset = TensorDataset(
        torch.from_numpy(X).float(),
        torch.from_numpy(y).float(),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader

# Example: Printing LR manually after each step
def print_lr(scheduler):
    print("Current Learning Rate:", scheduler.get_last_lr())

def shift_decoder_input(encoder_input_latlon_last, target_latlon):
    """
    Build the teacher-forcing decoder input for training.

    Previously, decoder input at output-timestep i was the ground-truth
    value being predicted at that exact same timestep i - so the model
    could just copy it through the residual connections instead of learning
    anything. Standard seq2seq teacher forcing shifts the target right by
    one: decoder input at position i is the true value from position i-1
    (or a start token for i=0), so predicting position i never has access
    to position i's own answer.

    encoder_input_latlon_last: (batch, 1, 2) - last known lat/lon from the
        input window, used as the start token.
    target_latlon: (batch, OUT_STEPS, 2) - ground truth targets.
    Returns: (batch, OUT_STEPS, 2) decoder input.
    """
    return torch.cat([encoder_input_latlon_last, target_latlon[:, :-1, :]], dim=1)

def save_scaler(scaler):
    train_config = load_config('./config_files/train_config.json')
    SCALER_TO_SAVE = train_config['SCALER_TO_SAVE']
    joblib.dump(scaler, SCALER_TO_SAVE)
    print(f"Scaler model saved(as {SCALER_TO_SAVE}) successfully.")

def load_scaler():
    inference_config = load_config('./config_files/inference_config.json')
    SCALER_TO_LOAD = inference_config['SCALER_TO_LOAD']
    scaler = joblib.load(SCALER_TO_LOAD)
    return scaler