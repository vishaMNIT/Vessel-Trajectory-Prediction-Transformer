import pandas as pd
import numpy as np
from scipy.interpolate import interp1d

def regularize_trajectory(df, division_indexes, trajectory_num, time_interval=2, features=None):
    """
    Interpolates AIS trajectory data to regular time intervals for a specific trajectory, 
    with constrained extrapolation.

    Parameters:
    - df (pd.DataFrame): DataFrame containing AIS data with columns like 'CumulativeSignalTimeDiff', 'LAT', 'LON', etc.
    - division_indexes (list): List of starting indices for each trajectory.
    - trajectory_num (int): The trajectory number to process (1-based index).
    - time_interval (int): Desired time interval for interpolation (default is 2 seconds).
    - features (list): List of features to interpolate (e.g., ['LAT', 'LON', 'Speed', 'Course']).
                       If None, all columns except 'CumulativeSignalTimeDiff' and 'MMSI' are interpolated.

    Returns:
    - pd.DataFrame: A new DataFrame with interpolated values for the specified trajectory.
    """
    # Get the start and end indices for the current trajectory
    start_index = division_indexes[trajectory_num - 1]
    end_index = division_indexes[trajectory_num] if trajectory_num < len(division_indexes) else len(df)

    # Extract the trajectory segment
    trajectory_segment = df.iloc[start_index:end_index]

    # Check if the segment is empty
    if trajectory_segment.empty:
        return pd.DataFrame()

    # Handle duplicate 'CumulativeSignalTimeDiff' values by removing them
    trajectory_segment = trajectory_segment.drop_duplicates(subset='CumulativeSignalTimeDiff', keep='first')

    # Ensure strictly increasing 'CumulativeSignalTimeDiff'
    if not trajectory_segment['CumulativeSignalTimeDiff'].is_monotonic_increasing:
        trajectory_segment['CumulativeSignalTimeDiff'] = np.maximum.accumulate(trajectory_segment['CumulativeSignalTimeDiff'])

    # Generate the new time grid
    max_time = trajectory_segment['CumulativeSignalTimeDiff'].max()
    if pd.isna(max_time) or max_time == 0:
        return pd.DataFrame()

    new_time_grid = np.arange(0, max_time + time_interval, time_interval)

    initial_base_date_time = trajectory_segment.iloc[0]['BaseDateTime']

    # Determine features to interpolate
    if features is None:
        features = [col for col in trajectory_segment.columns if col not in ['CumulativeSignalTimeDiff', 'MMSI']]

    # Interpolation for each feature
    interpolated_data = {'CumulativeSignalTimeDiff': new_time_grid}
    for column in features:
        x = trajectory_segment['CumulativeSignalTimeDiff']
        y = trajectory_segment[column]

        # Check for sufficient data to interpolate
        if len(x) < 2 or len(y) < 2:
            continue

        # Get the valid range for clipping extrapolated values
        min_y = y.min() - 0.1
        max_y = y.max() + 0.1

        # Create a linear interpolation function
        interp_func = interp1d(
            x, 
            y, 
            kind='linear',  # Linear interpolation
            fill_value="extrapolate"  # Allows extrapolation beyond the range
        )
        
        # Interpolate and clip extrapolated values
        interpolated_values = interp_func(new_time_grid)
        interpolated_values = np.clip(interpolated_values, min_y, max_y)
        interpolated_data[column] = interpolated_values

    # Add the MMSI column to the interpolated data
    interpolated_data['MMSI'] = trajectory_segment['MMSI'].iloc[0]

    # Convert to a DataFrame
    interpolated_df = pd.DataFrame(interpolated_data)

    # Adding the CumulativeTime to generate the supposed time stamp
    interpolated_df["TimeStamp"] = initial_base_date_time + pd.to_timedelta(interpolated_df['CumulativeSignalTimeDiff'], unit='m')

    return interpolated_df