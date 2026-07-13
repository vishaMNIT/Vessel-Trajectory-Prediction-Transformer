import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from VesselModel import Model
import torch
import torch.nn as nn
import plotly.graph_objects as go
import plotly.io as pio
from datetime import datetime, timedelta
from MiscFunctions import load_config, get_data_loader, load_scaler
from SeriesToSupervised import series_to_supervised
from VisualizeInFolium import generate_folium_map
from Preprocessing import preprocessing

# Load environment variables
inpipeline_config = load_config("./config_files/inpipeline_config.json")
train_config = load_config("./config_files/train_config.json")
inference_config = load_config("./config_files/inference_config.json")

IN_STEPS = inpipeline_config['IN_STEPS']
OUT_STEPS = inpipeline_config['OUT_STEPS']
IN_FEATURES = inpipeline_config['IN_FEATURES']
OUT_FEATURES = inpipeline_config['OUT_FEATURES']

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

MODEL_TO_LOAD_FILE_NAME = inference_config['MODEL_TO_LOAD_FILE_NAME']
SCALER_TO_LOAD = inference_config['SCALER_TO_LOAD']
raw_inferencing = inference_config['raw_inferencing']

# which trajectory index to test. if entered value is more than the available trajectories, it will output the last trajectory
iTH_TRAJECTORY_INDEX = inference_config['iTH_TRAJECTORY_INDEX']
csv_for_inference_file_path = inference_config['csv_for_inference_file_path']
inference_file_to_save_path = inference_config['inference_file_to_save_path']
mapping_class_idx_to_trajectory = np.array(inpipeline_config['raw_trajectories_file_path_N_end_port_N_trajname_N_sample_traj_index_N_save_preprocessed_filepaths'])[:, 2]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

curr_time = datetime.now()
print(curr_time)

print("Inference Config:", inference_config)
print("device => ", device)

def inference():
    if SCALER_TO_LOAD == "" or MODEL_TO_LOAD_FILE_NAME == "":
        print("No scaler or model file given.")
        return
    
    if raw_inferencing[0] == "True":
        preprocessed_df, starting_indices = preprocessing(csv_for_inference_file_path, raw_inferencing[1], raw_inferencing[2])
        preprocessed_df['traj_start'] = 0
        preprocessed_df.loc[starting_indices[:-1], 'traj_start'] = 1
        preprocessed_df['traj'] = raw_inferencing[3]
        test_data = preprocessed_df
    else:
        # Read the CSV file
        test_data = pd.read_csv(csv_for_inference_file_path, index_col=0)

    test_data.reset_index(inplace=True, drop=True)

    target_destination = mapping_class_idx_to_trajectory[int(test_data['traj'].values[0])]
    print("Target destination:", target_destination)
    test_data = test_data[list(test_data.columns[:4]) + ['traj_start']] # you can add columns here which u want to keep in dff1, for ex, 'traj'
    test_data.fillna(0, inplace=True)

    # Find starting indices of regular trajectories
    starting_indices_of_regular_trajectory_test = np.array(test_data[test_data['traj_start'] == 1].index)
    # generate_folium_map(test_data, starting_indices_of_regular_trajectory_test)
        
    test_data_values = test_data.values

    scaler = StandardScaler()
    scaler = load_scaler()

    # Fit and transform only the first 4 columns
    scaled_first_4_cols = scaler.transform(test_data_values[:, :4])

    # Concatenate transformed first 4 columns with the untouched last columns
    scaled_test_data_values = np.hstack((scaled_first_4_cols, test_data_values[:, 4:]))

    reframed_test_data = series_to_supervised(scaled_test_data_values, starting_indices_of_regular_trajectory_test, IN_STEPS, OUT_STEPS)
    X_test = reframed_test_data.values[:,:len(IN_FEATURES) * IN_STEPS]
    y_test = reframed_test_data.values[:,len(IN_FEATURES) * IN_STEPS:]

    # upon doing series_to_supervised, we get len(OUT_FEATURES) no of var, now we want len(IN_FEATURES) no of var in y
    y_test = y_test.reshape(-1, OUT_STEPS, len(IN_FEATURES))[:,:,:len(OUT_FEATURES)].reshape(-1, OUT_STEPS * len(OUT_FEATURES))

    # reshape into (data_len,timestep,features)
    X_test_reshaped = X_test.reshape(X_test.shape[0], IN_STEPS, len(IN_FEATURES))
    y_test_reshaped = y_test.reshape(y_test.shape[0], OUT_STEPS, len(OUT_FEATURES))

    X_test_reshaped = X_test_reshaped[:, :, :4]
    y_test_reshaped = np.concatenate([y_test_reshaped[:, :, :2], y_test_reshaped[:, :, 4:5]], axis=-1)

    test_loader = get_data_loader(X_test_reshaped, y_test_reshaped, batch_size)

    # Define the model and the layers
    model = Model(
        input_dim=4,
        output_dim=2,
        d_model=input_embedding_size,         # Model embedding size
        num_classes=4,
        feed_forward_dimension=feed_forward_size,
        input_sequence_length=input_sequence_length,     # Maximum input sequence length
        output_sequence_length=output_sequence_length,     # Maximum input sequence length
        batch_size=batch_size,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
        num_heads=num_heads
    ).to(device, non_blocking = True)

    print("Number of sub-trajectories:", batch_size * len(test_loader.dataset))

    output_softmax_layer = nn.Softmax(dim = -1)

    # EVALUATING THE MODEL
    # NOTE: inverse-transform of a StandardScaler is X*scale_ + mean_, where
    # scale_ is the std-dev (sqrt of var_) used during scaling. Using var_
    # directly here (as before) produced badly wrong coordinates whenever
    # the std-dev isn't ~1.
    mean_for_output = scaler.__dict__['mean_'][:2]
    var_for_output = scaler.__dict__['scale_'][:2]

    model.to(device)

    # LOAD SAVED BEST MODEL
    loaded_dict = torch.load(MODEL_TO_LOAD_FILE_NAME, map_location=device)
    model.load_state_dict(loaded_dict["transformer"])

    model.eval()

    idx_val_data = 0

    batch_num = int(iTH_TRAJECTORY_INDEX / batch_size)
    traj_idx_in_batch = iTH_TRAJECTORY_INDEX % batch_size

    with torch.no_grad():
        for test_batch in test_loader:
            if idx_val_data > batch_num: # WE SPECIFY THE INDEX OF THE TRAJECTORY TO VISUALIZE. RANGE = (1, 2663)
                break
            test_encoder_input, test_decoder_input = test_batch
            test_encoder_input = test_encoder_input.float().to(device)
            test_decoder_input = test_decoder_input.float().to(device)

            # Autoregressive generation - this is what a real ETA prediction
            # looks like at deployment time (no future ground truth
            # available to feed the decoder). See Model.generate().
            test_logits, test_output = model.generate(test_encoder_input, out_steps=test_decoder_input.shape[1])
            test_classify_target = test_batch[1][:, 0, 2:].long().to(device)  # Assuming target shape: (batch_size, 1)

            test_classify_pred = output_softmax_layer(test_logits)

            if(traj_idx_in_batch > len(test_encoder_input)):
                traj_idx_in_batch = len(test_encoder_input) - 1

            actual = test_decoder_input[:,:,:2][traj_idx_in_batch].float().cpu()
            before = test_encoder_input[traj_idx_in_batch].float().cpu()[:,:2]
            pred = test_output[traj_idx_in_batch].cpu()

            pred = var_for_output * pred.numpy() + mean_for_output
            actual = var_for_output * actual.numpy() + mean_for_output
            before = var_for_output * before.numpy() + mean_for_output

            test_classify_target = test_decoder_input.float().cpu()[:,0,2:]
            test_classify_pred = test_classify_pred.argmax(dim = -1)

            idx_val_data += 1

    # Generate Data (Replace 'before', 'actual', 'pred' with actual NumPy arrays)
    np.random.seed(0)

    array_12 = np.array(before)  # (12, 2)
    array_6_1 = np.array(actual)  # (6, 2)
    array_6_2 = np.array(pred)  # (6, 2)

    # Create figure
    fig = go.Figure()

    fig.add_trace(go.Scattermapbox(
        lat=[], lon=[], mode='lines+markers', name='Historical', line=dict(color='black')
    ))
    fig.add_trace(go.Scattermapbox(
        lat=[], lon=[], mode='lines+markers', name='Ground Truth', line=dict(color='blue')
    ))
    fig.add_trace(go.Scattermapbox(
        lat=[], lon=[], mode='lines+markers', name='Predicted', line=dict(color='red')
    ))

    # Define frames for animation
    frames = []

    for i in range(len(array_12)):
        frames.append(go.Frame(data=[
            go.Scattermapbox(lat=array_12[:i+1, 1], lon=array_12[:i+1, 0], mode='lines+markers', line=dict(color='black'), name='Historical')
        ], name=f'Frame {i}'))

    offset = len(array_12)
    for i in range(len(array_6_1)):
        frames.append(go.Frame(data=[
            go.Scattermapbox(lat=array_12[:, 1], lon=array_12[:, 0], mode='lines+markers', line=dict(color='black'), name='Historical'),
            go.Scattermapbox(lat=array_6_1[:i+1, 1], lon=array_6_1[:i+1, 0], mode='lines+markers', line=dict(color='blue'), name='Ground Truth'),
            go.Scattermapbox(lat=array_6_2[:i+1, 1], lon=array_6_2[:i+1, 0], mode='lines+markers', line=dict(color='red'), name='Predicted')
        ], name=f'Frame {offset + i}'))

    # Update layout with title
    fig.update_layout(
        title=f"<b>Target trajectory pattern : </b>{target_destination}<b><br>Predicted trajectory pattern : </b>{mapping_class_idx_to_trajectory[int(test_classify_pred[0].item())]} <br> ETA: {curr_time+timedelta(seconds=20*45)}",
        title_x=0.5,  # Center title
        title_y=0.95,  # Position it near the top
        title_font=dict(size=18),
        mapbox=dict(
            style='carto-positron',
            center=dict(lat=array_12[0][1], lon=array_12[0][0]),
            zoom=15
        ),
        updatemenus=[dict(
            type='buttons',
            showactive=False,
            buttons=[
                dict(label='Play',
                    method='animate',
                    args=[None, {'frame': {'duration': 200, 'redraw': True}, 'fromcurrent': True}]),
                dict(label='Pause',
                    method='animate',
                    args=[[None], {'frame': {'duration': 0, 'redraw': False}, 'mode': 'immediate'}])
            ]
        )]
    )

    fig.frames = frames

    # Save to HTML and open in browser
    html_file = inference_file_to_save_path
    pio.write_html(fig, file=html_file, auto_open=True)  # Opens in browser automatically

if __name__ == '__main__':
    inference()