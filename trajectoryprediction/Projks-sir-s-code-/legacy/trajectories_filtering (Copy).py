import pandas as pd
import json
import folium
import numpy as np
import time
from IPython.display import display, clear_output, HTML
from shapely.geometry import Point, Polygon
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from geopy.distance import geodesic
from dtaidistance import dtw
from preprocessing import preprocessing
import random

# Function to load JSON config files
def load_config(file_path):
    with open(file_path, 'r') as f:
        return json.load(f)

# Load environment variables
inpipeline_config = load_config("inpipeline_config.json")


def plot_sample_trajectory_on_map(final_df, starting_indices_of_regular_trajectory_unfiltered, sample_traj_idx):
    # Extract the sample trajectory
    sample_traj_start = starting_indices_of_regular_trajectory_unfiltered[sample_traj_idx]
    sample_traj_end = starting_indices_of_regular_trajectory_unfiltered[sample_traj_idx + 1]
    sample_traj = final_df[sample_traj_start:sample_traj_end][['LAT', 'LON']].dropna().astype(float).values  # Note: Folium uses (lat, lon)

    if sample_traj.shape[0] == 0:
        print("No valid trajectory found.")
        return

    # Get the center of the trajectory to initialize the map
    center_lat, center_lon = np.mean(sample_traj, axis=0)

    # Create a folium map centered at the mean location
    m = folium.Map(location=[center_lat, center_lon], zoom_start=12)

    # Add the trajectory as a polyline
    folium.PolyLine(sample_traj, color="blue", weight=3, opacity=0.7, tooltip="Sample Trajectory").add_to(m)

    # Add markers for start and end points
    folium.Marker(sample_traj[0], popup="Start", icon=folium.Icon(color="green")).add_to(m)
    folium.Marker(sample_traj[-1], popup="End", icon=folium.Icon(color="red")).add_to(m)

    # Save and display
    map_file = "sample_trajectory_map.html"
    m.save(map_file)

    return m  # Return map object for Jupyter/Colab visualization

# --- Filtering Functions ---
def adjust_trajectory_to_polygon(trajectory, polygon, max_outside_points=2):
    """
    If at most `max_outside_points` points are outside the polygon at the start or end, 
    adjust them by replacing them with the nearest inside point.
    """
    inside_points = [p for p in trajectory if Point(p).within(polygon)]
    outside_points = [p for p in trajectory if not Point(p).within(polygon)]
    
    if len(outside_points) > max_outside_points:
        return trajectory  # Too many points outside, reject it

    if not inside_points:  
        return trajectory  # No valid inside points, cannot fix

    # Find closest inside points and replace outside points
    adjusted_trajectory = []
    for i, point in enumerate(trajectory):
        if Point(point).within(polygon):
            adjusted_trajectory.append(point)
        else:
            # Replace with the nearest inside point
            closest_inside = min(inside_points, key=lambda p: haversine_distance(point, p))
            adjusted_trajectory.append(closest_inside)

    return np.array(adjusted_trajectory)

# --- Step 2: Create a bounding polygon ---
def create_bounding_polygon(trajectory, margin_km=2):
    """Create a polygon around a trajectory with a given margin (in km)."""
    
    # Ensure all coordinates are converted to float
    latitudes, longitudes = zip(*[(float(lat), float(lon)) for lat, lon in trajectory])

    min_lat, max_lat = min(latitudes), max(latitudes)
    min_lon, max_lon = min(longitudes), max(longitudes)
    
    # Approximate 1 degree lat/lon in km
    lat_margin = margin_km / 111  # 1 degree latitude ≈ 111 km
    lon_margin = margin_km / (111 * np.cos(np.radians((max_lat + min_lat) / 2)))  # Adjust for longitude

    polygon_coords = [
        (max_lat + lat_margin, min_lon - lon_margin),
        (max_lat + lat_margin, max_lon + lon_margin),
        (min_lat - lat_margin, max_lon + lon_margin),
        (min_lat - lat_margin, min_lon - lon_margin),
        (max_lat + lat_margin, min_lon - lon_margin)  # Close the polygon
    ]
    
    return Polygon(polygon_coords)

def haversine_distance(point1, point2):
    return geodesic(point1[::-1], point2[::-1]).km  

def compute_course(point1, point2):
    lon1, lat1 = np.radians(point1)
    lon2, lat2 = np.radians(point2)
    delta_lon = lon2 - lon1
    x = np.sin(delta_lon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(delta_lon)
    return np.degrees(np.arctan2(x, y)) % 360  

def is_trajectory_within_polygon(trajectory, polygon):
    return all(Point(p).within(polygon) for p in trajectory)

def trajectory_length_filter(trajectory, min_len=3, max_len=50):
    return min_len <= len(trajectory) <= max_len

def trajectory_similarity(sample, candidate, threshold=0.1):
    distance, _ = fastdtw(np.array(sample), np.array(candidate), dist=euclidean)
    return distance < threshold * len(sample)

def trajectory_similarity_dtw(sample, candidate, threshold=0.1):
    """Compute DTW distance for latitude and longitude separately, then sum them."""
    sample = np.array(sample)
    candidate = np.array(candidate)

    if sample.shape[1] != 2 or candidate.shape[1] != 2:
        raise ValueError("Trajectories must have shape (N, 2) for (lon, lat) coordinates.")

    # Compute DTW separately for latitude and longitude
    dtw_lon = dtw.distance(sample[:, 0], candidate[:, 0])  # Longitude
    dtw_lat = dtw.distance(sample[:, 1], candidate[:, 1])  # Latitude

    total_dtw = dtw_lon + dtw_lat  # Sum both distances

    # Normalize by trajectory length
    return total_dtw < threshold * len(sample)

def sudden_course_changes_count(trajectory, window=5, threshold=75):
    count = 0
    if len(trajectory) < window * 2:
        return count
    for i in range(window, len(trajectory) - window):
        prev_avg_course = np.mean([compute_course(trajectory[j], trajectory[j + 1]) for j in range(i - window, i)])
        next_avg_course = np.mean([compute_course(trajectory[j], trajectory[j + 1]) for j in range(i, i + window)])
        if abs(next_avg_course - prev_avg_course) > threshold:
            count += 1
    return count

def large_distance_jump_count(trajectory, max_distance=8):
    count = 0
    for i in range(len(trajectory) - 1):
        if haversine_distance(trajectory[i], trajectory[i + 1]) > max_distance:
            count += 1
    return count

def auto_filtering(final_df, starting_indices_of_regular_trajectory_unfiltered, sample_traj_idx = None):
    # --- If sample_traj_idx is None, Find a Suitable Trajectory ---
    if sample_traj_idx is None:
        # If sample_traj_idx is not found, we:
        # - Compute a mean bounding polygon from the first 100 trajectories.
        # - Find a trajectory with length near the median and no anomalies (sudden turns, jumps).
        # - Ensure it fits inside the polygon.
        # - If no valid trajectory is found, pick a random one.
        
        num_trajectories = min(100, len(starting_indices_of_regular_trajectory_unfiltered) - 1)

        if num_trajectories == 0:
            raise ValueError("Not enough trajectories to compute statistics.")

        # --- Compute Bounding Polygon from Mean of First 100 Trajectories ---
        all_traj_points = []
        trajectory_lengths = []

        for i in range(num_trajectories):
            traj_start = starting_indices_of_regular_trajectory_unfiltered[i]
            traj_end = starting_indices_of_regular_trajectory_unfiltered[i + 1]
            traj = final_df[traj_start:traj_end][['LON', 'LAT']].dropna().astype(float).values

            if traj.shape[0] > 0:
                all_traj_points.append(traj)
                trajectory_lengths.append(traj.shape[0])

        if not all_traj_points:
            raise ValueError("No valid trajectories available.")

        mean_trajectory = np.mean(np.concatenate(all_traj_points), axis=0).reshape(1, -1)
        bounding_polygon = create_bounding_polygon(mean_trajectory, margin_km=10)
        median_length = np.median(trajectory_lengths)

        for i in range(num_trajectories):
            traj_start = starting_indices_of_regular_trajectory_unfiltered[i]
            traj_end = starting_indices_of_regular_trajectory_unfiltered[i + 1]
            traj_length = traj_end - traj_start

            if min(50, median_length - 10) <= traj_length <= max(300, median_length + 10):
                traj = final_df[traj_start:traj_end][['LON', 'LAT']].dropna().astype(float).values

                if (
                    sudden_course_changes_count(traj, 5, 100) == 0 and
                    sudden_course_changes_count(traj, 2, 125) <= 10 and
                    large_distance_jump_count(traj) == 0 and
                    large_distance_jump_count(traj, max_distance=3.0) < 7 and
                    is_trajectory_within_polygon(traj, bounding_polygon)
                ):
                    sample_traj_idx = i
                    break

        # If no valid trajectory is found, randomly select one
        if sample_traj_idx is None:
            sample_traj_idx = random.randint(0, num_trajectories - 1)

    # Example usage (after running auto_filtering)
    plot_sample_trajectory_on_map(final_df, starting_indices_of_regular_trajectory_unfiltered, sample_traj_idx)

    sample_traj_df = final_df[starting_indices_of_regular_trajectory_unfiltered[sample_traj_idx]:starting_indices_of_regular_trajectory_unfiltered[sample_traj_idx + 1]]   
    sample_traj_df = sample_traj_df.reset_index(drop = True)

    # --- Step 1: Define the sample trajectory ---
    sample_trajectory = sample_traj_df[['LON', 'LAT']].dropna().astype(float).values

    bounding_polygon = create_bounding_polygon(sample_trajectory, margin_km=6.5)
    bounding_coords = list(bounding_polygon.exterior.coords)

    # --- Step 5: Visualization Loop ---
    filtered_trajectories = []

    for idx in range(0, len(starting_indices_of_regular_trajectory_unfiltered)):
        prev_final_df_end_idx = starting_indices_of_regular_trajectory_unfiltered[idx - 1]
        final_df_end_idx = starting_indices_of_regular_trajectory_unfiltered[idx]

        if final_df_end_idx == 0 or prev_final_df_end_idx >= final_df_end_idx:
            continue

        traj = final_df[prev_final_df_end_idx:final_df_end_idx][['LON', 'LAT']].dropna().astype(float).values

        # Check if trajectory is inside polygon or can be adjusted
        adjusted_traj = adjust_trajectory_to_polygon(traj, bounding_polygon)
        inside_polygon = is_trajectory_within_polygon(adjusted_traj, bounding_polygon)

        valid_length = trajectory_length_filter(adjusted_traj, max(20, sample_traj_df.shape[0] - 30), sample_traj_df.shape[0] + 300)
        similar = trajectory_similarity(sample_trajectory, adjusted_traj)
        # similar_dtw = trajectory_similarity_dtw(sample_trajectory, adjusted_traj)
        no_sudden_turns = sudden_course_changes_count(adjusted_traj, 5, 100) == 0
        no_frequent_sudden_turns = sudden_course_changes_count(adjusted_traj, 2, 125) <= 9
        no_large_jumps = large_distance_jump_count(adjusted_traj) == 0
        no_frequent_midium_jumps = large_distance_jump_count(adjusted_traj, max_distance=3.0) < 10

        accepted = all([inside_polygon, valid_length, similar, no_sudden_turns, no_frequent_sudden_turns, no_large_jumps, no_frequent_midium_jumps])

        # Add trajectory to filtered list if accepted
        if accepted:
            filtered_trajectories.append(idx)

    # --- Step 6: Output Results ---
    print(f"Filtered {len(filtered_trajectories)} Trajectories.")
    print(f"Total {len(starting_indices_of_regular_trajectory_unfiltered)} Trajectories.")
    # 7-8 min for ~2000 trajectories
    
    return final_df, filtered_trajectories
