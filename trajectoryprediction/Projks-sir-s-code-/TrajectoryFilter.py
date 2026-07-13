import folium
import numpy as np
from shapely.geometry import Point, Polygon
import fastdtw
from scipy.spatial.distance import euclidean
from geopy.distance import geodesic
from dtaidistance import dtw
from scipy.spatial import ConvexHull
from MiscFunctions import load_config
from shapely.geometry import MultiPoint, Polygon
import alphashape

# Load environment variables
inpipeline_config = load_config("./config_files/inpipeline_config.json")

# Loading all the config variables
find_sampling_polygon_margin = inpipeline_config['find_sampling_polygon_margin']
find_sampling_trajectories_to_use_count = inpipeline_config['find_sampling_trajectories_to_use_count']
find_sampling_remove_outliers_dtw_threshold = inpipeline_config['find_sampling_remove_outliers_dtw_threshold']
find_sampling_alpha = inpipeline_config['find_sampling_alpha']
find_sampling_concave_buffer_value = inpipeline_config['find_sampling_concave_buffer_value']
find_sampling_trajectories_length_delta = inpipeline_config['find_sampling_trajectories_length_delta']
find_sampling_trajectories_lower_limit_of_length = inpipeline_config['find_sampling_trajectories_lower_limit_of_length']
find_sampling_trajectories_upper_limit_of_length = inpipeline_config['find_sampling_trajectories_upper_limit_of_length']
find_sampling_trajectories_medium_course_window = inpipeline_config['find_sampling_trajectories_medium_course_window']
find_sampling_trajectories_sudden_course_window = inpipeline_config['find_sampling_trajectories_sudden_course_window']
find_sampling_trajectories_sudden_course_delta_angle = inpipeline_config['find_sampling_trajectories_sudden_course_delta_angle']
find_sampling_trajectories_medium_course_delta_angle = inpipeline_config['find_sampling_trajectories_medium_course_delta_angle']
find_sampling_trajectories_sudden_course_limit = inpipeline_config['find_sampling_trajectories_sudden_course_limit']
find_sampling_trajectories_medium_course_limit = inpipeline_config['find_sampling_trajectories_medium_course_limit']

find_sampling_trajectories_sudden_jump_max_distance = inpipeline_config['find_sampling_trajectories_sudden_jump_max_distance']
find_sampling_trajectories_medium_jump_max_distance = inpipeline_config['find_sampling_trajectories_medium_jump_max_distance']
find_sampling_trajectories_sudden_jump_limit = inpipeline_config['find_sampling_trajectories_sudden_jump_limit']
find_sampling_trajectories_medium_jump_limit = inpipeline_config['find_sampling_trajectories_medium_jump_limit']

filtering_trajectories_polygon_margin = inpipeline_config['filtering_trajectories_polygon_margin']
filtering_trajectories_lower_limit_of_length = inpipeline_config['filtering_trajectories_lower_limit_of_length']
filtering_trajectories_length_lower_delta = inpipeline_config['filtering_trajectories_length_lower_delta']
filtering_trajectories_length_upper_delta = inpipeline_config['filtering_trajectories_length_upper_delta']
filtering_trajectories_sudden_course_window = inpipeline_config['filtering_trajectories_sudden_course_window']

filtering_trajectories_medium_course_window = inpipeline_config['filtering_trajectories_medium_course_window']
filtering_trajectories_sudden_course_delta_angle = inpipeline_config['filtering_trajectories_sudden_course_delta_angle']
filtering_trajectories_medium_course_delta_angle = inpipeline_config['filtering_trajectories_medium_course_delta_angle']
filtering_trajectories_sudden_course_limit = inpipeline_config['filtering_trajectories_sudden_course_limit']
filtering_trajectories_medium_course_limit = inpipeline_config['filtering_trajectories_medium_course_limit']


filtering_trajectories_sudden_jump_max_distance = inpipeline_config['filtering_trajectories_sudden_jump_max_distance']
filtering_trajectories_medium_jump_max_distance = inpipeline_config['filtering_trajectories_medium_jump_max_distance']
filtering_trajectories_sudden_jump_limit = inpipeline_config['filtering_trajectories_sudden_jump_limit']
filtering_trajectories_medium_jump_limit = inpipeline_config['filtering_trajectories_medium_jump_limit']

filtering_trajectories_polygon_margin = inpipeline_config['filtering_trajectories_polygon_margin']
filtering_trajectories_alpha = inpipeline_config['filtering_trajectories_alpha']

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
def create_bounding_polygon_convexhull(trajectory, margin_km=2):
    """
    Create a convex hull around the trajectory with a margin (in km).
    """
    # Ensure all coordinates are float
    latitudes, longitudes = zip(*[(float(lat), float(lon)) for lat, lon in trajectory])

    # Convert trajectory to NumPy array
    points = np.array(list(zip(latitudes, longitudes)))

    # Compute convex hull
    hull = ConvexHull(points)
    hull_points = points[hull.vertices]

    # Expand the hull outward by a margin
    expanded_hull_points = []
    for lat, lon in hull_points:
        lat_margin = margin_km / 111  # 1 degree latitude ≈ 111 km
        lon_margin = margin_km / (111 * np.cos(np.radians(lat)))  # Adjust for longitude
        expanded_hull_points.append((lat + lat_margin, lon + lon_margin))
        expanded_hull_points.append((lat - lat_margin, lon - lon_margin))

    # Create a new convex hull for the expanded points
    expanded_hull = ConvexHull(np.array(expanded_hull_points))
    expanded_hull_polygon = Polygon(np.array(expanded_hull_points)[expanded_hull.vertices])

    return expanded_hull_polygon

def create_bounding_polygon_alphashape(trajectory, margin_km=2, alpha=0.1):
    """
    Create a concave hull (alpha shape) around the trajectory with a margin (in km).
    """
    if len(trajectory) < 3:
        raise ValueError("At least three points are required to create a bounding polygon.")

    # Convert trajectory points to NumPy array
    points = np.array(trajectory)

    # Compute the concave hull using alpha shape
    concave_hull = alphashape.alphashape(points, alpha)

    if concave_hull.is_empty:
        raise ValueError("Alpha shape resulted in an empty polygon. Try increasing alpha.")

    # Expand the boundary slightly by buffering
    margin_deg = margin_km / 111  # Convert km to degrees (approximation)
    bounding_polygon = concave_hull.buffer(margin_deg)  

    return bounding_polygon

def create_rectangular_bounding_polygon(trajectory, margin_km=2):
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

def create_bounding_box_to_find_sample_trajectory(all_traj_points, dtw_threshold = 5):
    def compute_mean_trajectory(all_traj_points):
        """Computes the mean trajectory using linear interpolation over a fixed number of points."""
        max_length = max(len(traj) for traj in all_traj_points)
        resampled_trajectories = []

        for traj in all_traj_points:
            indices = np.linspace(0, len(traj) - 1, max_length)
            resampled_traj = np.array([
                np.interp(indices, np.arange(len(traj)), traj[:, dim]) for dim in range(2)
            ]).T
            resampled_trajectories.append(resampled_traj)

        return np.mean(resampled_trajectories, axis=0)

    # Compute the mean trajectory
    mean_trajectory = compute_mean_trajectory(all_traj_points)

    # Compute DTW distance for each trajectory
    threshold = dtw_threshold  # Increase threshold to be more lenient
    filtered_trajectories = []
    distances = []

    for traj in all_traj_points:
        distance, _ = fastdtw.fastdtw(traj, mean_trajectory, dist=euclidean)
        distances.append(distance)
        if distance < threshold:
            filtered_trajectories.append(traj)

    # Debugging: Print some distances
    print("Min DTW distance:", min(distances))
    print("Max DTW distance:", max(distances))
    print("Median DTW distance:", np.median(distances))
    print(f"Number of trajectories before filtering: {len(all_traj_points)}")
    print(f"Number of trajectories after filtering: {len(filtered_trajectories)}")

    # Ensure there are valid trajectories
    if not filtered_trajectories:
        print("No trajectories passed the filter. Using all trajectories instead.")
        filtered_trajectories = all_traj_points  # Fallback: Use all points

    # Flatten the remaining points
    filtered_points = np.concatenate(filtered_trajectories)

    # Compute the concave hull (alpha shape)
    concave_hull = alphashape.alphashape(filtered_points, find_sampling_alpha)

    # Expand slightly if necessary
    bounding_polygon = concave_hull.buffer(find_sampling_concave_buffer_value)
    bounding_coords = list(bounding_polygon.exterior.coords)

    return bounding_polygon, bounding_coords

def haversine_distance(point1, point2):
    return geodesic(point1[::-1], point2[::-1]).km  

def compute_course(point1, point2, min_distance=0.1):
    # Calculate the distance between the points first
    # distance = compute_distance(point1, point2)
    # if distance < min_distance:
    #     return 0  # Consider a course of 0 if points are too close (effectively no turn)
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

def trajectory_similarity(sample, candidate, threshold=0.15):
    distance, _ = fastdtw.fastdtw(np.array(sample), np.array(candidate), dist=euclidean)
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

def compute_distance(p1, p2):
    # Haversine formula to calculate distance between two lat/lon points
    lat1, lon1 = np.radians(p1)
    lat2, lon2 = np.radians(p2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return 6371 * c  # Earth radius in km

def sudden_course_changes_count(trajectory, window=5, threshold=75, min_distance=0.1):
    count = 0
    if len(trajectory) < window * 2:
        return count
    for i in range(window, len(trajectory) - window):
        prev_courses = [compute_course(trajectory[j], trajectory[j + 1]) for j in range(i - window, i)]
        next_courses = [compute_course(trajectory[j], trajectory[j + 1]) for j in range(i, i + window)]

        prev_avg_course = 0
        next_avg_course = 0

        for i in range(len(prev_courses)):
            prev_course = prev_courses[i]
            if prev_course >= 270 and prev_course <= 360:
                prev_avg_course += prev_course - 360
            else:
                prev_avg_course += prev_course
                
        prev_avg_course /= window
        if(prev_avg_course < 0):
            prev_avg_course += 360


        for i in range(len(next_courses)):
            next_course = next_courses[i]
            if next_course >= 270 and next_course <= 360:
                next_avg_course += next_course - 360
            else:
                next_avg_course += next_course
                
        next_avg_course /= window
        if(next_avg_course < 0):
            next_avg_course += 360
            
        delta = abs(next_avg_course - prev_avg_course)

        if min(delta, abs(delta - 360)) > threshold:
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
        
        num_trajectories = min(find_sampling_trajectories_to_use_count, len(starting_indices_of_regular_trajectory_unfiltered) - 1)

        if num_trajectories == 0:
            raise ValueError("Not enough trajectories to compute statistics.")

        # --- Compute Bounding Polygon from Mean of First 100 Trajectories ---
        all_traj_points = []
        trajectory_lengths = []

        for i in range(0, num_trajectories):
            traj_start = starting_indices_of_regular_trajectory_unfiltered[i]
            traj_end = starting_indices_of_regular_trajectory_unfiltered[i + 1]
            traj = final_df[traj_start:traj_end][['LON', 'LAT']].dropna().astype(float).values

            if traj.shape[0] > 0:
                all_traj_points.append(traj)
                trajectory_lengths.append(traj.shape[0])

        if not all_traj_points:
            raise ValueError("No valid trajectories available.")
        
        bounding_polygon, _ = create_bounding_box_to_find_sample_trajectory(all_traj_points, find_sampling_remove_outliers_dtw_threshold)

        # all_points = np.concatenate(all_traj_points)
        # concave_hull = alphashape.alphashape(all_points, find_sampling_alpha) # Adjust alpha: smaller values make it tighter, larger make it looser
        # bounding_polygon = concave_hull.buffer(find_sampling_concave_buffer_value)  # Expand slightly (adjust value as needed)

        median_length = np.median(trajectory_lengths)

        for i in range(0, num_trajectories):
            traj_start = starting_indices_of_regular_trajectory_unfiltered[i]
            traj_end = starting_indices_of_regular_trajectory_unfiltered[i + 1]
            traj_length = traj_end - traj_start
        
            if max(find_sampling_trajectories_lower_limit_of_length, median_length - find_sampling_trajectories_length_delta) <= traj_length <= max(find_sampling_trajectories_upper_limit_of_length, median_length + find_sampling_trajectories_length_delta):
                traj = final_df[traj_start:traj_end][['LON', 'LAT']].dropna().astype(float).values

                if (
                    sudden_course_changes_count(traj, find_sampling_trajectories_sudden_course_window, find_sampling_trajectories_sudden_course_delta_angle) <= find_sampling_trajectories_sudden_course_limit and
                    sudden_course_changes_count(traj, find_sampling_trajectories_medium_course_window, find_sampling_trajectories_medium_course_delta_angle) <= find_sampling_trajectories_medium_course_limit and
                    large_distance_jump_count(traj, find_sampling_trajectories_sudden_jump_max_distance) == find_sampling_trajectories_sudden_jump_limit and
                    large_distance_jump_count(traj, find_sampling_trajectories_medium_jump_max_distance) <= find_sampling_trajectories_medium_jump_limit and
                    is_trajectory_within_polygon(traj, bounding_polygon)
                ):
                    sample_traj_idx = i
                    break

        # If no valid trajectory is found, back out
        if sample_traj_idx is None:
            print("No sample trajectory found. "
            "Please check your trajectories and then either give a sample_traj_idx to the Traj filter function yourself "
            "or relax the sample traj finding criteria. "
            "Returning back right now.")
            return
        
    print("sample_traj_idx =>", sample_traj_idx)

    sample_traj_df = final_df[starting_indices_of_regular_trajectory_unfiltered[sample_traj_idx]:starting_indices_of_regular_trajectory_unfiltered[sample_traj_idx + 1]]   
    sample_traj_df = sample_traj_df.reset_index(drop = True)

    # Example usage (after running auto_filtering)
    plot_sample_trajectory_on_map(final_df, starting_indices_of_regular_trajectory_unfiltered, sample_traj_idx)

    # --- Step 1: Define the sample trajectory ---
    sample_trajectory = sample_traj_df[['LON', 'LAT']].dropna().astype(float).values

    bounding_polygon = create_bounding_polygon_alphashape(sample_trajectory, margin_km=filtering_trajectories_polygon_margin, alpha=filtering_trajectories_alpha)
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
        # adjusted_traj = traj
        inside_polygon = is_trajectory_within_polygon(adjusted_traj, bounding_polygon)

        valid_length = trajectory_length_filter(adjusted_traj, max(filtering_trajectories_lower_limit_of_length, sample_traj_df.shape[0] - filtering_trajectories_length_lower_delta), sample_traj_df.shape[0] + filtering_trajectories_length_upper_delta)
        similar = trajectory_similarity(sample_trajectory, adjusted_traj)
        # similar_dtw = trajectory_similarity_dtw(sample_trajectory, adjusted_traj)

        no_sudden_turns = sudden_course_changes_count(adjusted_traj, filtering_trajectories_sudden_course_window, filtering_trajectories_sudden_course_delta_angle) <= filtering_trajectories_sudden_course_limit
        no_frequent_medium_sudden_turns = sudden_course_changes_count(adjusted_traj, filtering_trajectories_medium_course_window, filtering_trajectories_medium_course_delta_angle) <= filtering_trajectories_medium_course_limit

        no_large_jumps = large_distance_jump_count(adjusted_traj, filtering_trajectories_sudden_jump_max_distance) == filtering_trajectories_sudden_jump_limit
        no_frequent_midium_jumps = large_distance_jump_count(adjusted_traj, max_distance=filtering_trajectories_medium_jump_max_distance) <= filtering_trajectories_medium_jump_limit

        accepted = all([inside_polygon, 
                        valid_length, 
                        similar, 
                        # similar_dtw, 
                        no_sudden_turns, 
                        no_frequent_medium_sudden_turns, 
                        no_large_jumps, 
                        no_frequent_midium_jumps])

        # Add trajectory to filtered list if accepted
        if accepted:
            filtered_trajectories.append(idx)

    # --- Step 6: Output Results ---
    print(f"Filtered {len(filtered_trajectories)} Trajectories.")
    print(f"Total {len(starting_indices_of_regular_trajectory_unfiltered)} Trajectories.")
    
    return final_df, filtered_trajectories
