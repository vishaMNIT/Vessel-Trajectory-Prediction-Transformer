from Preprocessing import preprocessing
from TrajectoryFilter import auto_filtering
from GenerateFilteredDF import generateFilteredDF
from MiscFunctions import load_config
from VisualizeInFolium import visualization_folium_map, generate_folium_map
from FetchInput import split_and_save_trajectories

# Load environment variables
inpipeline_config = load_config("./config_files/inpipeline_config.json")
print("PreTrain Config:", inpipeline_config)

timestamps = inpipeline_config['timestamps']
raw_csv_folder_path = inpipeline_config['raw_csv_folder_path']
raw_trajectories_file_path_N_end_port_N_trajname_N_sample_traj_index_N_save_preprocessed_filepaths = inpipeline_config['raw_trajectories_file_path_N_end_port_N_trajname_N_sample_traj_index_N_save_preprocessed_filepaths']
filtered_csv_folder_path = inpipeline_config['filtered_csv_folder_path']

if __name__ == '__main__':
    for i in range(0, len(raw_trajectories_file_path_N_end_port_N_trajname_N_sample_traj_index_N_save_preprocessed_filepaths)):
        file_name, end_port, trajectory_name, sample_traj_idx, save_preprocessed_data = raw_trajectories_file_path_N_end_port_N_trajname_N_sample_traj_index_N_save_preprocessed_filepaths[i]
        raw_csv_path = raw_csv_folder_path + file_name

        sample_traj_idx = sample_traj_idx if sample_traj_idx >= 0 else None

        # Preprocess the data
        final_df_initial_timestamp, starting_indices_of_regular_trajectory_unfiltered_initial_timestamp = preprocessing(raw_csv_path, end_port, time_interval=timestamps[0])

        if save_preprocessed_data != "":
            final_df_initial_timestamp['traj_start'] = 0
            final_df_initial_timestamp.loc[starting_indices_of_regular_trajectory_unfiltered_initial_timestamp[:-1], 'traj_start'] = 1
            final_df_initial_timestamp.to_csv(save_preprocessed_data)

        # filtering out the bad trajectories
        final_df_initial_timestamp, selected_indices = auto_filtering(final_df_initial_timestamp, starting_indices_of_regular_trajectory_unfiltered_initial_timestamp, sample_traj_idx)

        # Generate the filtered DataFrame
        final_df1_initial_timestamp, starting_indices_of_regular_trajectory_filtered = generateFilteredDF(final_df_initial_timestamp, starting_indices_of_regular_trajectory_unfiltered_initial_timestamp, selected_indices, i, True, f'{filtered_csv_folder_path}filtered_{file_name[:-4]}_csv_endingat_{end_port}_tinterval_{timestamps[0]:.2f}.csv')

        for j in range(1, len(timestamps)):
            timestamp = timestamps[j]

            final_df_timestamp, starting_indices_of_regular_trajectory_unfiltered_timestamp = preprocessing(raw_csv_path, end_port, time_interval=timestamp)
            # final_df_timestamp, selected_indices = auto_filtering(final_df_timestamp, starting_indices_of_regular_trajectory_unfiltered_timestamp)
            generateFilteredDF(final_df_timestamp, starting_indices_of_regular_trajectory_unfiltered_timestamp, selected_indices, i, True, f'{filtered_csv_folder_path}filtered_{file_name[:-4]}_csv_endingat_{end_port}_tinterval_{timestamp:.2f}.csv')

    
    # Spliting filtered data to train, val and test data
    split_and_save_trajectories(filtered_csv_folder_path)

    # generated all the timestamps files for the trajectories in the folder - filtered_csv_path
    # Now we can train the model