import pandas as pd
import numpy as np
import json
from RegularizeTrajectory import regularize_trajectory
from MiscFunctions import load_config

# Load environment variables
inpipeline_config = load_config("./config_files/inpipeline_config.json")

def preprocessing(input_csv_path, end_port, time_interval = 0.5):
    df = pd.read_csv(input_csv_path)

    df = df.dropna()
    df['entry_time'] = pd.to_datetime(df['entry_time'], format="%Y-%m-%dT%H:%M:%S.%f", errors='coerce')
    df['exit_time'] = pd.to_datetime(df['exit_time'], format="%Y-%m-%dT%H:%M:%S.%f", errors='coerce')
    df = df[~df['entry_time'].isna()]
    df = df[~df['exit_time'].isna()]

    df = df[df['end_port'] != 'unknown']
    df = df[df['end_port'] == end_port]
    df['Course'] = np.where(df['Course'] > 180, df['Course'] - 360, df['Course'])

    df['BaseDateTime'] = df['BaseDateTime'].astype(str)
    df['BaseDateTime'] = pd.to_datetime(df['BaseDateTime'], errors='coerce')
    df['BaseDateTime'] = pd.to_datetime(df['BaseDateTime'])
    df.sort_values(by=['MMSI', 'BaseDateTime'], inplace=True)

    # Calculate the SignalTimeDiff in minutes
    df['SignalTimeDiff'] = df.groupby('MMSI')['BaseDateTime'].diff().dt.total_seconds() / 60

    # Fill NaN (for the first entry of each ship) with 0
    df['SignalTimeDiff'].fillna(0, inplace=True)

    # Convert to float (optional) or keep as it is
    df['SignalTimeDiff'] = df['SignalTimeDiff'].astype(float)

    df.drop(columns = [df.columns[0]], inplace = True)

    df['CumulativeSignalTimeDiff'] = pd.Series(np.zeros(df.shape[0]))

    df.reset_index(inplace=True)
    df.drop(columns = [df.columns[0]], inplace = True)

    # Make a copy of the DataFrame to avoid SettingWithCopyWarning
    df = df.copy()

    # Step 1: Drop rows where SignalTimeDiff is 0 and the row above has the same MMSI
    mask_signal_time_zero = (df['SignalTimeDiff'] == 0)
    mask_same_mmsi_above = (df['MMSI'] == df['MMSI'].shift())
    rows_to_drop_zero_diff = mask_signal_time_zero & mask_same_mmsi_above

    # mask_big_course_change = (abs(df['Course'] - df['Course'].shift()) >= 15)

    # mask_big_speed_change = (abs(df['Speed'] - df['Speed'].shift()) >= 5)

    df = df[~rows_to_drop_zero_diff]

    # Reset the index after dropping rows
    df.reset_index(drop=True, inplace=True)

    # Create a mask where cumulative sum should reset (SignalTimeDiff >= 30) and different mmsi and also big course change
    reset_mask = (df['SignalTimeDiff'] >= inpipeline_config['new_trajectory_reset_interval']) | (~mask_same_mmsi_above)

    # Initialize the cumulative column with zeros, ensuring it's of float type
    df['CumulativeSignalTimeDiff'] = 0.0  # Use float initialization

    # Initialize a variable to track the cumulative sum
    cumsum = 0

    # List to store the indices where cumsum resets
    division_indexes = []

    # Loop through rows to calculate the cumulative sum with resets
    for idx, row in df.iterrows():
        if reset_mask[idx]:
            # Reset cumulative sum to 0 at the current index
            cumsum = 0
            df.loc[idx, 'CumulativeSignalTimeDiff'] = cumsum  # Use .loc for setting values
            # Store the index where cumsum resets
            division_indexes.append(idx)
        else:
            # Add SignalTimeDiff to cumulative sum for subsequent rows
            cumsum += row['SignalTimeDiff']
            df.loc[idx, 'CumulativeSignalTimeDiff'] = cumsum  # Use .loc for setting values

    df1 = df[['MMSI', 'LAT', 'LON', 'Speed', 'Course', 'SignalTimeDiff', "CumulativeSignalTimeDiff", "BaseDateTime"]]

    ########################################################################## TO REVIEW ############################################################################################################
    # # Initialize a list to store indices of trajectories with non-strictly increasing CumulativeSignalTimeDiff
    # invalid_indices = []

    # # Iterate over all trajectories
    # for trajectoryNum in range(len(division_indexes)):
    #     start_index = division_indexes[trajectoryNum - 1] if trajectoryNum > 0 else 0
    #     end_index = division_indexes[trajectoryNum]
    #     trajectory_segment = df1.iloc[start_index:end_index]
    #     p = trajectory_segment['CumulativeSignalTimeDiff'].values

    #     # Check if p is strictly increasing
    #     is_equal = all(p[i] == p[i+1] for i in range(len(p) - 1))

    #     # If the values are equal (not strictly increasing), mark the trajectory's indices for removal
    #     if is_equal:
    #         invalid_indices.extend(range(start_index, end_index))  # Add indices to invalid list
    #         print(f"Trajectory {trajectoryNum} is invalid due to non-strictly increasing CumulativeSignalTimeDiff.")

    # # Remove the invalid indices from df1
    # df1_cleaned = df1.drop(index=invalid_indices)

    # # Check the number of removed rows
    # print(f"Total number of removed rows: {len(invalid_indices)}")


    # Assuming df is your DataFrame, and you have already adjusted Course to be in [-180, 180]
    # If course is measured in degrees from North:
    df['Vx'] = df['Speed'] * np.sin(np.radians(df['Course']))  # Eastward component
    df['Vy'] = df['Speed'] * np.cos(np.radians(df['Course']))  # Northward component

    # Drop the original Speed and Course columns
    df.drop(columns=['Speed', 'Course'], inplace=True)
    # journey_start_timestamp = 

    final_df = pd.DataFrame(columns=['CumulativeSignalTimeDiff', 'MMSI', 'BaseDateTime'] + inpipeline_config['IN_FEATURES'])

    # Array to store starting indices of each trajectory
    starting_indices_of_regular_trajectory = [0]

    # Creating df2 and storing the starting indices
    dfs = []  # Temporary list to hold DataFrames before concatenation
    for i in range(1, len(division_indexes)):
        trajectory_df = regularize_trajectory(df, division_indexes, i, time_interval, inpipeline_config['IN_FEATURES'][:4])
        
        if not trajectory_df.empty:  # Check if the DataFrame is not empty
            starting_indices_of_regular_trajectory.append(trajectory_df.shape[0] + starting_indices_of_regular_trajectory[len(starting_indices_of_regular_trajectory) - 1])  # Store the starting index
            dfs.append(trajectory_df)

    final_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


    final_df.drop(columns= ['MMSI', 'CumulativeSignalTimeDiff'], inplace = True)
    # final_df.rename(columns={"CumulativeSignalTimeDiff": "Time"}, inplace = True)

    # if(save_csv_file == True):
    #     final_df.to_csv(csv_file_path, index = False)
    # if(save_indices == True):
    #     with open(indices_file_path, "w") as f:
    #         json.dump(starting_indices_of_regular_trajectory, f, indent=4)

    return final_df, starting_indices_of_regular_trajectory