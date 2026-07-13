MAIN FILES TO RUN:
1. Inpipeline.py - Reads the csv file from folder 'raw_csv_files' and preprocesses it, filters the trajectories by first finding a suitable sample trajectory and filtering all the trajectory which are similar to this sample. Although, you can also provide a trajectory index in the inpipeline_config.json file(Default is -1, which would allow it to find the sample trajectory automatically). it then generates filtered csv files with different time intervals with their corresponding names in folder 'filtered_csv'. It also gives these trajectories a class column named 'traj'. It would be later used to do classification for the type of trajectory pattern.
2. Training.py - it reads the filtered csv from the folder 'filtered_csv'. Trains the model with input features for 'IN_STEPS' no of steps - [lat, lon, Vx, Vy] and outputs the features [lat, lon, traj_class] for 'OUT_STEPS' number of steps. Currently, it takes initial 82% of data from each csv files for training and rest is for testing.
3. Inference.py - Takes input of the csv_file mentioned in the inference_config.json. Also require the scaler(.pkl) file and the model file(.pth file). Saves a HTML file for visualization of the results. for raw inference(if the file you are trying to test is a raw file, you can change the raw_inferencing list in the inference_config.json. the list corresponds to => [True or False for raw inferencing, destination port in the raw file which you want to test, trajectory class(you can check the class idx in the train_config.json), Time interval]

CHANGELOG (2026-07-01):
If you can read this, edits are landing in this exact folder (og_vessel_eta_prediction - Copy), not somewhere else.
Fixed this session:
  1. Training.py - val_loss was computed from stale training-loop variables instead of validation ones.
  2. VesselModel.py - cross-attention discarded its q_layer projection, used raw unprojected input instead.
  3. Losses.py - MultiTaskLoss reparameterized (log_var instead of sigma) to remove a NaN risk.
  4. SeriesToSupervised.py - vectorized the windowing function (was a slow per-row Python loop).
  5. MiscFunctions.py - DataLoader rebuilt as TensorDataset with num_workers=0 (was 10 workers copying a
     Python-list dataset - likely root cause of "won't finish an epoch, laptop gets slow").
  6. Losses.py - fixed a lat/lon column swap in haversine_loss (data is [LON, LAT, ...], code had them reversed).
  7. Inference.py - fixed inverse-scaling to use scaler.scale_ (std dev) instead of scaler.var_ (variance).
  8. VesselModel.py / Training.py / Inference.py / Evaluate.py - fixed decoder answer-leakage: decoder input
     is now shifted right by one step (teacher forcing) during training, and Inference.py/Evaluate.py now
     generate autoregressively via Model.generate() instead of feeding in the ground-truth future position.
  9. VesselModel.py - removed a per-batch, per-sample Python loop that rebuilt always-empty padding masks
     on every forward pass; replaced with a causal mask precomputed once.
Added: Evaluate.py - aggregate test-set evaluation script (mean haversine error per step + classification
  accuracy), which did not exist before.
