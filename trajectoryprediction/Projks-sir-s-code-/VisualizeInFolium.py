from IPython.display import display, clear_output, HTML
import folium
import time
import pandas as pd

# use this in a jupyter notebook, either this function or copy and run directly
def visualization_folium_map(df, starting_indices_of_regular_trajectory):
    # CHOOSE ONE SAMPLE TRAJECTORY
    prev_final_df_end_idx = 0

    # JavaScript for sending index to the Flask server
    js_code = """
    <script>
    function saveIdx(idx) {
        fetch("http://127.0.0.1:5000/save_idx?value=" + idx)
        .then(response => response.json())
        .then(data => console.log("Index saved:", data))
        .catch(error => console.error("Error saving index:", error));
    }
    </script>
    """

    for idx in range(prev_final_df_end_idx, len(starting_indices_of_regular_trajectory)):
        final_df_end_idx = starting_indices_of_regular_trajectory[idx]
        if final_df_end_idx == 0:
            continue

        traj_df = df[prev_final_df_end_idx : final_df_end_idx]

        # Center the map at the midpoint of the trajectory
        folium_map = folium.Map(location=[traj_df['LAT'].mean(), traj_df['LON'].mean()], zoom_start=10)

        # Add trajectory points as tiny markers for better visibility
        for _, row in traj_df.iterrows():
            folium.CircleMarker(
                location=[row['LAT'], row['LON']],
                radius=0.3,  # Very small to avoid overlapping
                color="blue",
                fill=True,
                fill_opacity=0.5
            ).add_to(folium_map)

        # Display idx permanently on the map
        folium.Marker(
            location=[traj_df['LAT'].mean(), traj_df['LON'].mean()],
            icon=folium.DivIcon(
                icon_size=(250, 36),
                icon_anchor=(125, 18),
                html=f'<div style="font-size: 14pt; color: red; font-weight: bold;">Idx: {idx}</div>'
            )
        ).add_to(folium_map)

        # Display map dynamically
        clear_output(wait=True)
        display(HTML(folium_map._repr_html_()))
        time.sleep(1)
        prev_final_df_end_idx = final_df_end_idx
        
def generate_folium_map(df, starting_indices_of_regular_trajectory, output_html="trajectory_map.html"):
    folium_map = folium.Map(location=[df['LAT'].mean(), df['LON'].mean()], zoom_start=8)

    # JavaScript function to save index and allow download
    js_code = '''
    <script>
    let selectedIdx = null;
    function saveIdx(idx) {
        selectedIdx = idx;
        alert("Selected index: " + idx);
    }
    function downloadIdx() {
        if (selectedIdx === null) {
            alert("No index selected!");
            return;
        }
        const blob = new Blob([selectedIdx], { type: "text/plain" });
        const link = document.createElement("a");
        link.href = URL.createObjectURL(blob);
        link.download = "selected_idx.txt";
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
    }
    </script>
    '''

    # Add trajectory points and markers
    prev_final_df_end_idx = 0
    for idx in range(len(starting_indices_of_regular_trajectory)):
        final_df_end_idx = starting_indices_of_regular_trajectory[idx]
        if final_df_end_idx == 0:
            continue

        traj_df = df[prev_final_df_end_idx:final_df_end_idx]

        for _, row in traj_df.iterrows():
            folium.CircleMarker(
                location=[row['LAT'], row['LON']],
                radius=1,
                color="blue",
                fill=True,
                fill_opacity=0.5
            ).add_to(folium_map)

        # Clickable marker for selecting index
        folium.Marker(
            location=[traj_df['LAT'].mean(), traj_df['LON'].mean()],
            icon=folium.DivIcon(
                html=f'<div onclick="saveIdx({idx})" style="cursor:pointer;font-size:14pt;color:red;font-weight:bold;">Idx: {idx}</div>'
            )
        ).add_to(folium_map)

        prev_final_df_end_idx = final_df_end_idx

    # Add download button
    folium_map.get_root().html.add_child(folium.Element(js_code))
    folium_map.get_root().html.add_child(folium.Element('<button onclick="downloadIdx()" style="position: fixed; top: 10px; left: 10px; z-index: 9999;">Download Selected Index</button>'))

    # Save map as HTML
    folium_map.save(output_html)
    print(f"Map saved to {output_html}. Open it in a browser to interact.")

      
def generate_folium_map_using_csv(csv_path, output_html="trajectory_map.html"):
    df = pd.read_csv(csv_path)
    starting_indices_of_regular_trajectory = list(df[df['traj_start'] == 1].index)

    folium_map = folium.Map(location=[df['LAT'].mean(), df['LON'].mean()], zoom_start=8)

    # JavaScript function to save index and allow download
    js_code = '''
    <script>
    let selectedIdx = null;
    function saveIdx(idx) {
        selectedIdx = idx;
        alert("Selected index: " + idx);
    }
    function downloadIdx() {
        if (selectedIdx === null) {
            alert("No index selected!");
            return;
        }
        const blob = new Blob([selectedIdx], { type: "text/plain" });
        const link = document.createElement("a");
        link.href = URL.createObjectURL(blob);
        link.download = "selected_idx.txt";
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
    }
    </script>
    '''

    # Add trajectory points and markers
    prev_final_df_end_idx = 0
    for idx in range(len(starting_indices_of_regular_trajectory)):
        final_df_end_idx = starting_indices_of_regular_trajectory[idx]
        if final_df_end_idx == 0:
            continue

        traj_df = df[prev_final_df_end_idx:final_df_end_idx]

        for _, row in traj_df.iterrows():
            folium.CircleMarker(
                location=[row['LAT'], row['LON']],
                radius=1,
                color="blue",
                fill=True,
                fill_opacity=0.5
            ).add_to(folium_map)

        # Clickable marker for selecting index
        folium.Marker(
            location=[traj_df['LAT'].mean(), traj_df['LON'].mean()],
            icon=folium.DivIcon(
                html=f'<div onclick="saveIdx({idx})" style="cursor:pointer;font-size:14pt;color:red;font-weight:bold;">Idx: {idx}</div>'
            )
        ).add_to(folium_map)

        prev_final_df_end_idx = final_df_end_idx

    # Add download button
    folium_map.get_root().html.add_child(folium.Element(js_code))
    folium_map.get_root().html.add_child(folium.Element('<button onclick="downloadIdx()" style="position: fixed; top: 10px; left: 10px; z-index: 9999;">Download Selected Index</button>'))

    # Save map as HTML
    folium_map.save(output_html)
    print(f"Map saved to {output_html}. Open it in a browser to interact.")