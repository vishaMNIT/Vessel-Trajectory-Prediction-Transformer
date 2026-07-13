import pandas as pd

def generateFilteredDF(final_df, starting_indices_of_regular_trajectory_unfiltered, selected_indices, traj, save_csv_file = False, csv_file_path = ""):
    # Initialize an empty DataFrame with the same columns as final_df
    df_concat = pd.DataFrame([], columns=final_df.columns)

    # Initialize a list to store the starting indices of the new trajectory
    starting_indices_of_regular_trajectory_filtered = []

    # Iterate over selected indices
    for i in selected_indices:
        # Find the starting index for the current trajectory
        start_from = i - 1  # selected_indices are 1-based, so adjust for 0-based indexing

        # Get the corresponding subset of final_df for the current trajectory
        # Ensure that the range is valid
        if start_from < 0 or i >= len(starting_indices_of_regular_trajectory_unfiltered):
            continue  # Skip invalid indices

        start_index = starting_indices_of_regular_trajectory_unfiltered[start_from]
        end_index = starting_indices_of_regular_trajectory_unfiltered[i] if i < len(starting_indices_of_regular_trajectory_unfiltered) else len(final_df)
        
        # Get the subset of final_df for the current trajectory
        df = final_df[start_index:end_index]
        
        # Reset index and drop the old index column
        df.reset_index(drop=True, inplace=True)
        
        # Append the current trajectory data to the new concatenated DataFrame
        df_concat = pd.concat([df_concat, df])

        # Append the new starting index of the trajectory
        starting_indices_of_regular_trajectory_filtered.append(len(df_concat) - len(df))

    # Now df_concat contains the selected trajectories
    # Update final_df with the new concatenated DataFrame
    df_concat = df_concat.reset_index().drop(columns = ['index'])
    final_df = df_concat

    # Display the resulting DataFrame and the new list of starting indices
    # print("Concatenated DataFrame shape:", final_df.shape)
    # print("New Starting Indices of Trajectory:", starting_indices_of_regular_trajectory_filtered)
    
    # Add a new column 'traj_start' initialized to 0
    final_df['traj_start'] = 0
    # Ensure indices are within bounds
    valid_indices = [i for i in starting_indices_of_regular_trajectory_filtered if 0 <= i < len(final_df)]
    # Set traj_start to 1 for these indices
    final_df.loc[valid_indices, 'traj_start'] = 1
    # list(final_df[final_df['traj_start'] == 1].index) == starting_indices_of_regular_trajectory_filtered[:-1] // validation

    final_df['traj'] = traj

    if(save_csv_file == True):
        final_df.to_csv(csv_file_path)

    return final_df, starting_indices_of_regular_trajectory_filtered