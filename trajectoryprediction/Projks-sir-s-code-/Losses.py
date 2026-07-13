import torch
import torch.nn as nn
import numpy as np

def haversine_loss(y_pred, y_true, eps=1e-7):
    # NOTE: data column order throughout this project is [LON, LAT, ...]
    # (see filtered_csv/*.csv headers). Column 0 is LONGITUDE, column 1 is
    # LATITUDE. This function previously had them swapped - it used cos of
    # the longitude value where the haversine formula requires cos(latitude)
    # to scale the longitude delta. Fixed below.

    # Convert degrees to radians
    y_pred = torch.deg2rad(y_pred)
    y_true = torch.deg2rad(y_true)

    # col 0 = LON, col 1 = LAT
    dlon = y_pred[..., 0] - y_true[..., 0]
    dlat = y_pred[..., 1] - y_true[..., 1]

    # Clip values to prevent numerical instability
    lat1 = torch.clamp(y_true[..., 1], min=-np.pi/2, max=np.pi/2)
    lat2 = torch.clamp(y_pred[..., 1], min=-np.pi/2, max=np.pi/2)
   
    # Add epsilon to avoid taking sqrt of negative numbers due to precision
    a = torch.sin(dlat/2)**2 + \
        torch.cos(lat1) * torch.cos(lat2) * torch.sin(dlon/2)**2
    a = torch.clamp(a, min=0.0, max=1.0)  # Ensure a is between 0 and 1
   
    c = 2 * torch.asin(torch.sqrt(a + eps))
    R = 3440.065
    return torch.mean(R*c)

def inverse_transform_and_haversine(scaler, scaled_coords1, scaled_coords2):
    """
    Perform inverse scaling on scaled coordinates and compute Haversine distance.

    Parameters:
    scaler: The fitted StandardScaler instance used for scaling.
    scaled_coords1: Tensor of shape (batch, seq_len, 4) with scaled lat, lon, course, and speed.
    scaled_coords2: Tensor of shape (batch, seq_len, 4) with scaled lat, lon, course, and speed.

    Returns:
    Tensor of shape (batch, seq_len) with Haversine distances in nautical miles.
    """
    # global sc1, sc2
    # sc1, sc2 = scaled_coords1, scaled_coords2
   
    device = scaled_coords1.device
    dtype = scaled_coords1.dtype
   
    batch, seq_length, _ = scaled_coords1.size()
    place_1 = torch.zeros(batch, seq_length, 4)
    place_2 =  torch.zeros(batch, seq_length, 4)
   
    place_1[..., :2] = scaled_coords1
    place_2[..., :2] = scaled_coords2
   
    # Extract scaler parameters for use in PyTorch operations
    scaler_mean = torch.tensor(scaler.mean_, device=device, dtype=dtype)
    scaler_scale = torch.tensor(scaler.scale_, device=device, dtype=dtype)

    # print("place_1 shape", place_1.shape)
    # print("scaler_scale shape", scaler_scale.shape)
    # print("scaler_mean shape", scaler_mean.shape)

    # Perform inverse scaling
    coords1_actual = place_1.to(device) * scaler_scale + scaler_mean
    coords2_actual = place_2.to(device) * scaler_scale + scaler_mean

    # Extract latitude and longitude (first two features)
    coords1_latlon = coords1_actual[..., :2]
    coords2_latlon = coords2_actual[..., :2]

    # Compute Haversine distance
    return haversine_loss(coords1_latlon, coords2_latlon)

class MultiTaskLoss(nn.Module):
    """
    Kendall et al. (2018) homoscedastic uncertainty weighting, reparameterized
    with log_var instead of sigma. log_var is unconstrained (can be any real
    number), so unlike the sigma-based version, training can never push it
    negative and produce log(negative) = NaN.
    """
    def __init__(self):
        super().__init__()
        self.log_var_a = nn.Parameter(torch.zeros(1))  # log(sigma_a^2), starts at sigma=1
        self.log_var_b = nn.Parameter(torch.zeros(1))

    def forward(self, loss_a, loss_b):
        precision_a = torch.exp(-self.log_var_a)
        precision_b = torch.exp(-self.log_var_b)
        total_loss = (0.5 * precision_a * loss_a + 0.5 * self.log_var_a +
                      0.5 * precision_b * loss_b + 0.5 * self.log_var_b)
        return total_loss