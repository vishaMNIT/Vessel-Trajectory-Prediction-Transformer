import numpy as np
import pandas as pd
import glob
import os
from MiscFunctions import load_config

# Load environment variables
inpipeline_config = load_config("./config_files/inpipeline_config.json")
train_config = load_config("./config_files/train_config.json")

def split_and_save_trajectories(folder_path = inpipeline_config['filtered_csv_folder_path'], output_folder="output_split"):
    # Output folders
    train_folder = os.path.join(output_folder, "train")
    val_folder = os.path.join(output_folder, "val")
    test_folder = os.path.join(output_folder, "test")

    os.makedirs(train_folder, exist_ok=True)
    os.makedirs(val_folder, exist_ok=True)
    os.makedirs(test_folder, exist_ok=True)

    # Get all CSV files
    csv_files = glob.glob(os.path.join(folder_path, "filtered*.csv"))
    print("Found CSV files:", csv_files)

    for file_path in csv_files:
        df = pd.read_csv(file_path, index_col=0)
        df.reset_index(inplace=True, drop=True)

        # Get trajectory start indices
        traj_start_indices = df[df['traj_start'] == 1].index.to_list()
        traj_start_indices.append(len(df))  # Add last index for slicing

        num_trajs = len(traj_start_indices) - 1
        n_train = int(num_trajs * (1 - train_config['VAL_SPLIT_RATIO'] - train_config['TEST_SPLIT_RATIO']))
        n_val = int(num_trajs * train_config['VAL_SPLIT_RATIO'])

        # Split indices
        train_idxs = traj_start_indices[:n_train]
        val_idxs = traj_start_indices[n_train:n_train + n_val]
        test_idxs = traj_start_indices[n_train + n_val:-1]

        def extract_trajectories(start_indices, label):
            data_parts = []
            for i, start in enumerate(start_indices):
                end = traj_start_indices[traj_start_indices.index(start) + 1]
                data_parts.append(df.iloc[start:end])
            return pd.concat(data_parts, ignore_index=True)

        train_df = extract_trajectories(train_idxs, "train")
        val_df = extract_trajectories(val_idxs, "val")
        test_df = extract_trajectories(test_idxs, "test")

        base_name = os.path.basename(file_path).replace(".csv", "")

        # Save to respective folders
        train_df.to_csv(os.path.join(train_folder, f"{base_name}_train.csv"))
        val_df.to_csv(os.path.join(val_folder, f"{base_name}_val.csv"))
        test_df.to_csv(os.path.join(test_folder, f"{base_name}_test.csv"))

        print(f"✔️ Processed and saved: {base_name}")

def fetchData1(split_folder):
    """
    Efficiently loads and concatenates all CSVs from a split folder.
    Returns:
    - Data as a NumPy array
    - Starting indices of trajectories (global indices)
    """
    file_list = [f for f in os.listdir(split_folder) if f.endswith('.csv')]
    assert file_list, f"No CSV files found in {split_folder}"

    dfs = []
    start_indices = []
    offset = 0

    for file_name in file_list:
        df = pd.read_csv(os.path.join(split_folder, file_name), index_col=0)
        df.reset_index(inplace=True, drop=True)

        # Record global start indices
        starts = df.index[df['traj_start'] == 1].to_numpy() + offset
        start_indices.extend(starts)

        # Drop the marker column
        df.drop(columns=['traj_start', 'TimeStamp'], inplace=True)
        dfs.append(df)

        offset += len(df)

    combined_df = pd.concat(dfs, ignore_index=True)
    return combined_df.to_numpy(), start_indices

def fetchData2(split_folder, shuffle=False, seed=42):
    """
    Loads all CSVs from the split folder, optionally shuffles full trajectories,
    and returns:
    - Data as a NumPy array
    - Start indices of trajectories
    """
    file_list = [f for f in os.listdir(split_folder) if f.endswith('.csv')]
    assert file_list, f"No CSV files found in {split_folder}"

    # Load all files and collect trajectory segments
    all_segments = []
    for file in file_list:
        df = pd.read_csv(os.path.join(split_folder, file), index_col=0).reset_index(drop=True)
        traj_starts = df.index[df['traj_start'] == 1].to_list() + [len(df)]  # add endpoint
        df.reset_index(inplace=True)
        segments = [df.iloc[start:end].copy() for start, end in zip(traj_starts[:-1], traj_starts[1:])]
        all_segments.extend(segments)

    # Optional shuffle
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(all_segments)

    # Rebuild full DataFrame
    for segment in all_segments:
        segment['traj_start'] = 0
    traj_start_indices = []
    idx = 0
    for segment in all_segments:
        segment.iloc[0, segment.columns.get_loc('traj_start')] = 1
        traj_start_indices.append(idx)
        idx += len(segment)

    combined_df = pd.concat(all_segments, ignore_index=True)

    # Return data without 'traj_start'
    return combined_df.drop(columns='traj_start').values, traj_start_indices