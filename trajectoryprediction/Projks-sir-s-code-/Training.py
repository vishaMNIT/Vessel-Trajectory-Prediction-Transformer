import os
import time
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from VesselModel import Model
from SeriesToSupervised import series_to_supervised
from Losses import inverse_transform_and_haversine as haversine_loss, MultiTaskLoss
from FetchInput import fetchData1, fetchData2, split_and_save_trajectories
from MiscFunctions import load_config, get_data_loader, print_lr, save_scaler, shift_decoder_input

# Load environment variables
inpipeline_config = load_config("./config_files/inpipeline_config.json")
train_config = load_config("./config_files/train_config.json")

filtered_csv_folder_path = inpipeline_config['filtered_csv_folder_path']
IN_STEPS = inpipeline_config['IN_STEPS']
OUT_STEPS = inpipeline_config['OUT_STEPS']
IN_FEATURES = inpipeline_config['IN_FEATURES']
OUT_FEATURES = inpipeline_config['OUT_FEATURES']
NUM_CLASSES = inpipeline_config['NUM_CLASSES']

# Extract only the required parameters
input_embedding_size = train_config["input_embedding_size"]
output_embedding_size = train_config["output_embedding_size"]
feed_forward_size = train_config["feed_forward_size"]
batch_size = train_config["batch_size"]
num_encoder_layers = train_config["num_encoder_layers"]
num_decoder_layers = train_config["num_decoder_layers"]
input_sequence_length = train_config["input_sequence_length"]
output_sequence_length = train_config["output_sequence_length"]
num_heads = train_config["num_heads"]
MODEL_TO_SAVE_FILE_NAME = train_config['MODEL_TO_SAVE_FILE_NAME']
EPOCHS = train_config['EPOCHS']
SCALER_TO_SAVE = train_config["SCALER_TO_SAVE"]
INITIAL_LR = train_config["INITIAL_LR"]
REDUCE_LR_FACTOR = train_config["REDUCE_LR_FACTOR"]
REDUCE_LR_PATIENCE = train_config["REDUCE_LR_PATIENCE"]
RESUME_TRAINING = train_config.get("RESUME_TRAINING", False)
EARLY_STOPPING_PATIENCE = train_config.get("EARLY_STOPPING_PATIENCE", None)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def training():
    print("device => ", device)
    # split_and_save_trajectories(filtered_csv_folder_path)

    (
        train_data_values, 
        starting_indices_of_regular_trajectory_train
    ) = fetchData1("./output_split/train/")

    (
        val_data_values, 
        starting_indices_of_regular_trajectory_val
    ) = fetchData1("./output_split/val/")

    print(train_data_values.shape, val_data_values.shape, len(starting_indices_of_regular_trajectory_train), len(starting_indices_of_regular_trajectory_val))

    scaler = StandardScaler()

    # Fit and transform only the first 4 columns of the train data
    scaled_first_4_cols = scaler.fit_transform(train_data_values[:, :4])

    # Concatenate transformed first 4 columns with the untouched last columns
    scaled_train_data_values = np.hstack((scaled_first_4_cols, train_data_values[:, 4:]))

    # Fit on the first 4 columns of val data
    scaled_first_4_cols = scaler.transform(val_data_values[:, :4])

    # Concatenate transformed first 4 columns with the untouched last columns
    scaled_val_data_values = np.hstack((scaled_first_4_cols, val_data_values[:, 4:]))

    if SCALER_TO_SAVE != "":
        save_scaler(scaler)

    reframed_train_data = series_to_supervised(scaled_train_data_values, starting_indices_of_regular_trajectory_train, IN_STEPS, OUT_STEPS)
    reframed_val_data = series_to_supervised(scaled_val_data_values, starting_indices_of_regular_trajectory_val, IN_STEPS, OUT_STEPS)

    X_train = reframed_train_data.values[:,:len(IN_FEATURES) * IN_STEPS]
    y_train = reframed_train_data.values[:,len(IN_FEATURES) * IN_STEPS:]

    # upon doing series_to_supervised, we get len(OUT_FEATURES) no of var, now we want len(IN_FEATURES) no of var in y
    y_train = y_train.reshape(-1, OUT_STEPS, len(IN_FEATURES))[:,:,:len(OUT_FEATURES)].reshape(-1, OUT_STEPS * len(OUT_FEATURES))

    X_val = reframed_val_data.values[:,:len(IN_FEATURES) * IN_STEPS]
    y_val = reframed_val_data.values[:,len(IN_FEATURES) * IN_STEPS:]

    # upon doing series_to_supervised, we get len(OUT_FEATURES) no of var, now we want len(IN_FEATURES) no of var in y
    y_val = y_val.reshape(-1, OUT_STEPS, len(IN_FEATURES))[:,:,:len(OUT_FEATURES)].reshape(-1, OUT_STEPS * len(OUT_FEATURES))

    # reshape into (data_len,timestep,features)
    X_train_reshaped = X_train.reshape(X_train.shape[0], IN_STEPS, len(IN_FEATURES))
    y_train_reshaped = y_train.reshape(y_train.shape[0], OUT_STEPS, len(OUT_FEATURES))

    # reshape into (data_len,timestep,features)
    X_val_reshaped = X_val.reshape(X_val.shape[0], IN_STEPS, len(IN_FEATURES))
    y_val_reshaped = y_val.reshape(y_val.shape[0], OUT_STEPS, len(OUT_FEATURES))

    X_train_reshaped = X_train_reshaped[:, :, :4]
    # y_train_reshaped_dest = y_train_reshaped[:, :, 2:]
    y_train_reshaped = np.concatenate([y_train_reshaped[:, :, :2], y_train_reshaped[:, :, 4:5]], axis=-1)

    X_val_reshaped = X_val_reshaped[:, :, :4]
    # y_val_reshaped_dest = y_val_reshaped[:, :, 2:]
    y_val_reshaped = np.concatenate([y_val_reshaped[:, :, :2], y_val_reshaped[:, :, 4:5]], axis=-1)

    train_loader = get_data_loader(X_train_reshaped, y_train_reshaped, batch_size)
    val_loader = get_data_loader(X_val_reshaped, y_val_reshaped, batch_size)

    # Define the model and the layers
    model = Model(
        input_dim=4,
        output_dim=2,
        d_model=input_embedding_size,         # Model embedding size
        num_classes=NUM_CLASSES,
        feed_forward_dimension=feed_forward_size,
        input_sequence_length=input_sequence_length,     # Maximum input sequence length
        output_sequence_length=output_sequence_length,     # Maximum input sequence length
        batch_size=batch_size,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
        num_heads=num_heads
    ).to(device, non_blocking = True)

    # Loss and optimizer

    # DOING class distribution
    class_distribution_df = pd.DataFrame(y_val_reshaped[:, 0, 2], columns=["class"])
    # Count occurrences of each class and sort by class label
    class_counts = class_distribution_df["class"].value_counts().sort_index()
    # Convert to PyTorch tensor
    num_samples_per_class = torch.tensor(class_counts.values, dtype=torch.float32, device=device)
    # Compute total samples
    total_samples = num_samples_per_class.sum()
    # Compute class weights (inverse frequency normalization)
    weights = total_samples / num_samples_per_class
    weights = weights / weights.sum()  # Normalize
    # Define loss function with computed weights
    criterion_classify = nn.CrossEntropyLoss(weight=weights)

    loss_fn = MultiTaskLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=INITIAL_LR)
    # Learning rate scheduler
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=REDUCE_LR_FACTOR, patience=REDUCE_LR_PATIENCE)

    # Variables to track the best model
    best_val_loss = float('inf')
    start_epoch = 0
    epochs_since_improvement = 0

    # Resume from a previous checkpoint instead of always starting from
    # random weights. Without this, bumping EPOCHS in the config and
    # re-running would silently throw away any training already done.
    if RESUME_TRAINING and MODEL_TO_SAVE_FILE_NAME and os.path.exists(MODEL_TO_SAVE_FILE_NAME):
        checkpoint = torch.load(MODEL_TO_SAVE_FILE_NAME, map_location=device)
        model.load_state_dict(checkpoint["transformer"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if "loss_fn" in checkpoint:
            loss_fn.load_state_dict(checkpoint["loss_fn"])
        best_val_loss = checkpoint.get("valLoss", float('inf'))
        start_epoch = checkpoint.get("epoch", 0)
        print(f"Resumed from {MODEL_TO_SAVE_FILE_NAME}: starting at epoch {start_epoch + 1}, "
              f"best val loss so far {best_val_loss:.4f}")
    else:
        print("Starting training from scratch (no checkpoint found or RESUME_TRAINING is false).")

    print("training started")
    print(f"train batches/epoch: {len(train_loader)}, val batches/epoch: {len(val_loader)}, batch_size: {batch_size}")

    # TRAINING AND VALIDATION
    for epoch in range(start_epoch, EPOCHS):
        ################## Training phase ##################
        model.train()
        epoch_start_time = time.time()
        train_phase_time = 0.0

        total_loss = 0
        total_loss1 = 0
        total_loss2 = 0

        for batch_idx, batch in enumerate(train_loader):
            batch_start_time = time.time()
            encoder_input, target = batch
            encoder_input = encoder_input.float().to(device)
            target = target.float().to(device)

            target_latlon = target[:, :, :2]
            # Teacher forcing with the target SHIFTED right by one step (see
            # shift_decoder_input docstring) - previously this fed the exact
            # value being predicted as the decoder's own input for that same
            # step, which let the model trivially copy it through instead of
            # learning to forecast.
            decoder_input = shift_decoder_input(encoder_input[:, -1:, :2], target_latlon)

            logits, output = model(encoder_input, decoder_input)
            classify_target = target[:, 0, 2:].long().to(device)  # Assuming target shape: (batch_size, 1)

            # Compute loss
            loss1 = haversine_loss(scaler, output, target_latlon)
            loss2 = criterion_classify(logits, classify_target.reshape(-1))
            loss = loss_fn(loss1, loss2)
            
            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_loss1 += loss1.item()
            total_loss2 += loss2.item()

            train_phase_time += time.time() - batch_start_time
            if batch_idx == 49:
                # Snapshot after 50 batches so we don't have to wait a full
                # epoch to see whether batch_size=512 actually helped.
                avg_batch_ms = (train_phase_time / 50) * 1000
                print(f"  [epoch {epoch+1}] first 50 train batches: {avg_batch_ms:.1f} ms/batch "
                      f"-> projected train-phase time: {avg_batch_ms * len(train_loader) / 1000:.1f}s")

        avg_train_loss = total_loss / len(train_loader)
        avg_train_loss1 = total_loss1 / len(train_loader)
        avg_train_loss2 = total_loss2 / len(train_loader)

        ################## Validation phase ##################
        model.eval()

        total_val_loss = 0.0
        total_val_loss1 = 0.0
        total_val_loss2 = 0.0

        with torch.no_grad():
            for val_batch in val_loader:
                val_encoder_input, val_target = val_batch
                val_encoder_input = val_encoder_input.float().to(device)
                val_target = val_target.float().to(device)

                val_target_latlon = val_target[:, :, :2]
                val_decoder_input = shift_decoder_input(val_encoder_input[:, -1:, :2], val_target_latlon)

                val_logits, val_output = model(val_encoder_input, val_decoder_input)
                val_classify_target = val_target[:, 0, 2:].long().to(device)  # Assuming target shape: (batch_size, 1)

                # Compute val loss
                val_loss1 = haversine_loss(scaler, val_output, val_target_latlon)
                val_loss2 = criterion_classify(val_logits, val_classify_target.reshape(-1))
                val_loss = loss_fn(val_loss1, val_loss2)

                total_val_loss += val_loss.item()
                total_val_loss1 += val_loss1.item()
                total_val_loss2 += val_loss2.item()

        avg_val_loss = total_val_loss / len(val_loader)
        avg_val_loss1 = total_val_loss1 / len(val_loader)
        avg_val_loss2 = total_val_loss2 / len(val_loader)

        epoch_total_time = time.time() - epoch_start_time
        print(f"Epoch {epoch+1}, Train Loss: {avg_train_loss:.4f}, Validation Loss: {avg_val_loss:.4f}")
        print(f"Epoch {epoch+1}, Train Loss1: {avg_train_loss1:.4f}, Validation Loss1: {avg_val_loss1:.4f}")
        print(f"Epoch {epoch+1}, Train Loss2: {avg_train_loss2:.4f}, Validation Loss2: {avg_val_loss2:.4f}")
        print(f"Epoch {epoch+1}, train-phase time: {train_phase_time:.1f}s, total epoch time (train+val): {epoch_total_time:.1f}s")

        # Learning rate scheduler step
        scheduler.step(avg_val_loss)
        print_lr(scheduler)  # Print updated learning rate

        # Save the best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_since_improvement = 0

            if MODEL_TO_SAVE_FILE_NAME != "":
                save_dict = {
                    "transformer": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "loss_fn": loss_fn.state_dict(),
                    "epoch": epoch + 1,
                    "valLoss": best_val_loss
                }
                # MODEL_FILE_NAME
                torch.save(save_dict, MODEL_TO_SAVE_FILE_NAME)

                print(f"New best model saved (as {MODEL_TO_SAVE_FILE_NAME}) at epoch {epoch+1} with validation loss {best_val_loss:.4f}")
            else:
                print(f"New best model found at epoch {epoch+1} with validation loss {best_val_loss:.4f}")
        else:
            epochs_since_improvement += 1
            if EARLY_STOPPING_PATIENCE is not None and epochs_since_improvement >= EARLY_STOPPING_PATIENCE:
                print(f"No improvement in validation loss for {epochs_since_improvement} epochs "
                      f"(patience={EARLY_STOPPING_PATIENCE}). Stopping early at epoch {epoch+1}.")
                break

if __name__ == '__main__':
    training()