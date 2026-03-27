import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches  
import contextily as cx
from pathlib import Path
import matplotlib.patheffects as pe
import re
from matplotlib.lines import Line2D 

# ------------------- USER SETTINGS -------------------
INPUT_CSV = Path("On-vehicle/rq4/FINAL_finetuned_and_nonFT_trajectories.csv")
OUTPUT_DIR = Path("replication/rq4-On-vehicle/RQ4_Weather_Maps")
os.makedirs(os.path.dirname(OUTPUT_DIR), exist_ok=True)
BUFFER_M = 50

# --- MAP OFFSET TUNING (To align trajectories with high-res contextily tiles) ---
# NOTE: This is now only applied to the ZOOM map
OFFSET_X = 0.2 # Adjust X-mercator shift here
OFFSET_Y = -0.6 # Adjust Y-mercator shift here

# --- Independent Box Dimensions & Rotation ---
START_BOX_WIDTH_M = 40   
START_BOX_HEIGHT_M = 15  
START_BOX_ANGLE_DEG = -30    

END_BOX_LENGTH_M = 40   
END_BOX_WIDTH_M = 15 
END_BOX_ANGLE_DEG = -3    

# --- FAIL TYPE MAPPINGS  ---
FAIL_COLORS = {
    "1": "#D32F2F", # Red       (Lane Fail)
    "2": "#7B1FA2", # Purple    (Collision)
    "3": "#00BCD4", # Cyan      (Understeer)
    "4": "#E91E63", # Pink      (Oversteer)
    "5": "#795548"  # Brown     (Unsafe Start)
}

FAIL_LABELS = {
    "1": "Type 1: Lane Fail",
    "2": "Type 2: Collision",
    "3": "Type 3: Understeer",
    "4": "Type 4: Oversteer",
    "5": "Type 5: Unsafe Start"
}
# -----------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)
    
    # Removed the global offset shift here so the main map stays unshifted
    
    nom_df = df[df["bag_name"] == "nominal"]
    if nom_df.empty:
        raise ValueError("Could not find 'nominal' data in the CSV!")
        
    ref_xm = nom_df["x_mercator"].values
    ref_ym = nom_df["y_mercator"].values

    # --- 1. GROUP BAGS BY WEATHER CATEGORY ---
    other_df = df[df["bag_name"] != "nominal"]
    unique_bags = other_df["bag_name"].unique()
    
    bags_by_weather = {'fog': [], 'mud': [], 'raindrops': [], 'nominal': [], 'wetground': [],'sun': []}
    
    for bag_name in unique_bags:
        lower_bag = bag_name.lower()
        if 'fog' in lower_bag:
            bags_by_weather['fog'].append(bag_name)
        elif 'mud' in lower_bag:
            bags_by_weather['mud'].append(bag_name)
        elif 'raindrop' in lower_bag:
            bags_by_weather['raindrops'].append(bag_name)
        elif 'nominal' in lower_bag and bag_name != 'nominal':
            bags_by_weather['nominal'].append(bag_name)
        elif 'wetground' in lower_bag:
            bags_by_weather['wetground'].append(bag_name)
        elif 'sun' in lower_bag:
            bags_by_weather['sun'].append(bag_name)

    # --- 2. PLOT EACH WEATHER CATEGORY ---
    for weather_cat, bag_names in bags_by_weather.items():
        if not bag_names:
            continue 
            
        print(f"Plotting & Analyzing Weather Bundle: {weather_cat.upper()}...")
        
        # --- DIVERSE FAILURE FILTERING & SUCCESS OVERRIDES ---
        successful_bags = []
        failed_bags_by_type = {}

        for b in bag_names:
            bag_data = other_df[other_df["bag_name"] == b]
            
            # OVERRIDE RULE 1: Explicit SUCCESS string
            if "success" in b.lower():
                completed = True
            else:
                if "fail_segment" in bag_data.columns:
                    fail_segment_val = str(bag_data["fail_segment"].iloc[0]).strip()
                    completed = (fail_segment_val.lower() == "success")
                else:
                    xm_temp = bag_data["x_mercator"].values
                    ym_temp = bag_data["y_mercator"].values
                    dist_to_finish = np.hypot(xm_temp[-1] - ref_xm[-1], ym_temp[-1] - ref_ym[-1]) if len(xm_temp) > 0 else 999
                    completed = bool(dist_to_finish <= 60.0)
                
                # OVERRIDE RULE 2: Unknown Fail Type mapped to Success
                if not completed:
                    fail_match = re.search(r'fail_type_(\d+)', b.lower())
                    if not fail_match or fail_match.group(1) not in FAIL_COLORS:
                        completed = True
                
            if completed:
                successful_bags.append(b)
            else:
                fail_match = re.search(r'fail_type_(\d+)', b.lower())
                f_type = fail_match.group(1) 
                if f_type not in failed_bags_by_type:
                    failed_bags_by_type[f_type] = []
                failed_bags_by_type[f_type].append(b)

        selected_failed_bags = []
        types_available = list(failed_bags_by_type.keys())
        
        # Round-robin selection to maximize diversity (Max 3)
        while len(selected_failed_bags) < 3 and types_available:
            for t in list(types_available): 
                if failed_bags_by_type[t]:
                    selected_failed_bags.append(failed_bags_by_type[t].pop(0))
                    if len(selected_failed_bags) >= 3:
                        break
                else:
                    types_available.remove(t)

        # Merge successful runs with our 3 diverse failures
        bag_names = successful_bags + selected_failed_bags
        
        if not bag_names:
            print(f"  No runs found for {weather_cat.upper()}. Skipping map generation.")
            continue
        
        def get_sort_key(b):
            match = re.search(r'_(\d+)$', b)
            num = int(match.group(1)) if match else 0
            is_nonft = 1 if "NONFT" in b.upper() else 0
            return (num, is_nonft)
            
        bag_names.sort(key=get_sort_key)
        
        # --- SETUP MAP FIGURES (Main & Zoom) ---
        fig_map, ax_map = plt.subplots(figsize=(10, 8))
        fig_zoom, ax_zoom = plt.subplots(figsize=(8, 8)) 
        
        seen_fail_types = set()
        fail_type_to_bag_map = {} 
        zoom_target_x = None
        zoom_target_y = None
        
        # Plot Baseline on Main Map (Unshifted)
        ax_map.plot(ref_xm, ref_ym, linewidth=0.5, color="#2E7D32", zorder=2, alpha=0.8, label="Nominal (Baseline)",
                    path_effects=[pe.Stroke(linewidth=1.5, foreground='white'), pe.Normal()])
        
        # Plot Baseline on Zoom Map (Shifted)
        ax_zoom.plot(ref_xm + OFFSET_X, ref_ym + OFFSET_Y, linewidth=0.5, color="#2E7D32", zorder=2, alpha=0.8, label="Nominal (Baseline)",
                     path_effects=[pe.Stroke(linewidth=1.5, foreground='white'), pe.Normal()])
        
        # Modified box functions to accept specific coordinate arrays
        def get_start_box(rx, ry):
            return patches.Rectangle((rx[0] - START_BOX_WIDTH_M/2, ry[0] - START_BOX_HEIGHT_M/2), 
                START_BOX_WIDTH_M, START_BOX_HEIGHT_M, angle=START_BOX_ANGLE_DEG, rotation_point='center',
                facecolor='#42A5F5', edgecolor='#1565C0', linewidth=1.5, linestyle='--', alpha=0.25, zorder=1)
                
        def get_end_box(rx, ry):
            idx_back = min(10, len(rx) - 1) 
            dx = rx[-1] - rx[-idx_back]
            dy = ry[-1] - ry[-idx_back]
            auto_angle_deg = np.degrees(np.arctan2(dy, dx))
            shift_back_m = (END_BOX_LENGTH_M / 2) - 10 
            center_x = rx[-1] - shift_back_m * np.cos(np.radians(auto_angle_deg))
            center_y = ry[-1] - shift_back_m * np.sin(np.radians(auto_angle_deg))
            return patches.Rectangle((center_x - END_BOX_LENGTH_M / 2, center_y - END_BOX_WIDTH_M / 2), 
                END_BOX_LENGTH_M, END_BOX_WIDTH_M, angle=auto_angle_deg-END_BOX_ANGLE_DEG, rotation_point='center',
                facecolor='#EF5350', edgecolor='#C62828', linewidth=1.5, linestyle='--', alpha=0.25, zorder=1)

        # Add boxes to Main Map (Unshifted)
        ax_map.add_patch(get_start_box(ref_xm, ref_ym))
        ax_map.add_patch(get_end_box(ref_xm, ref_ym))
        
        # Add boxes to Zoom Map (Shifted)
        ax_zoom.add_patch(get_start_box(ref_xm + OFFSET_X, ref_ym + OFFSET_Y))
        ax_zoom.add_patch(get_end_box(ref_xm + OFFSET_X, ref_ym + OFFSET_Y))

        plot_x_vals = list(ref_xm)
        plot_y_vals = list(ref_ym)

        for i, bag_name in enumerate(bag_names):
            bag_data = other_df[other_df["bag_name"] == bag_name]
            xm = bag_data["x_mercator"].values
            ym = bag_data["y_mercator"].values
            
            # Shifted variants for the Zoom map
            xm_z = xm + OFFSET_X
            ym_z = ym + OFFSET_Y
            
            plot_x_vals.extend(xm[~np.isnan(xm)])
            plot_y_vals.extend(ym[~np.isnan(ym)])
            
            is_nonft = "NONFT" in bag_name.upper()
            line_color = "#E65100" if is_nonft else "#1565C0"
            traj_label = "Non Fine-tuned" if is_nonft else "Fine-tuned"
            z_order = 3 if is_nonft else 4

            # Apply identical override logic to plotting
            if "success" in bag_name.lower():
                completed = True
            else:
                if "fail_segment" in bag_data.columns:
                    fail_segment_val = str(bag_data["fail_segment"].iloc[0]).strip()
                    completed = (fail_segment_val.lower() == "success")
                else:
                    dist_to_finish = np.hypot(xm[-1] - ref_xm[-1], ym[-1] - ref_ym[-1]) if len(xm) > 0 else 999
                    completed = bool(dist_to_finish <= 60.0)
                    
                if not completed:
                    fail_match = re.search(r'fail_type_(\d+)', bag_name.lower())
                    if not fail_match or fail_match.group(1) not in FAIL_COLORS:
                        completed = True

            # --- MAP PLOTTING (Main Map: Unshifted | Zoom Map: Shifted) ---
            ax_map.plot(xm, ym, linewidth=0.5, color=line_color, alpha=0.85, zorder=z_order, label=traj_label,
                        path_effects=[pe.Stroke(linewidth=1.5, foreground='white', alpha=0.7), pe.Normal()])
            ax_zoom.plot(xm_z, ym_z, linewidth=0.5, color=line_color, alpha=0.85, zorder=z_order, label=traj_label,
                         path_effects=[pe.Stroke(linewidth=1.5, foreground='white', alpha=0.7), pe.Normal()])
            
            # --- COLORED FAILURE MARKERS / SUCCESS MARKERS ---
            if len(xm) > 0:
                if not completed:
                    fail_match = re.search(r'fail_type_(\d+)', bag_name.lower())
                    f_type = fail_match.group(1) 
                    seen_fail_types.add(f_type)
                    
                    if f_type not in fail_type_to_bag_map:
                        fail_type_to_bag_map[f_type] = []
                    if bag_name not in fail_type_to_bag_map[f_type]:
                        fail_type_to_bag_map[f_type].append(bag_name)
                    
                    marker_color = FAIL_COLORS[f_type]
                    
                    # Plot Failure Markers
                    ax_map.plot(xm[-1], ym[-1], marker='X', color=marker_color, 
                                linestyle='None', markeredgecolor='white', markeredgewidth=1.0, markersize=10, zorder=5)
                    ax_zoom.plot(xm_z[-1], ym_z[-1], marker='X', color=marker_color, 
                                 linestyle='None', markeredgecolor='white', markeredgewidth=1.0, markersize=10, zorder=5)
                    
                    if zoom_target_x is None:
                        # Zoom target based on shifted coordinates so the contextily maps load correctly
                        zoom_target_x = xm_z[-1]
                        zoom_target_y = ym_z[-1]
                else:
                    # Plot SUCCESS MARKER (Circle)
                    ax_map.plot(xm[-1], ym[-1], marker='o', color=line_color, 
                                linestyle='None', markeredgecolor='white', markeredgewidth=0.8, markersize=6, zorder=5)
                    ax_zoom.plot(xm_z[-1], ym_z[-1], marker='o', color=line_color, 
                                 linestyle='None', markeredgecolor='white', markeredgewidth=0.8, markersize=6, zorder=5)

        # --- MAP FORMATTING & SAVING (MAIN MAP) ---
        if plot_x_vals and plot_y_vals:
            xmin, xmax = np.nanmin(plot_x_vals) - BUFFER_M, np.nanmax(plot_x_vals) + BUFFER_M
            ymin, ymax = np.nanmin(plot_y_vals) - BUFFER_M, np.nanmax(plot_y_vals) + BUFFER_M
            ax_map.set_xlim(xmin, xmax)
            ax_map.set_ylim(ymin, ymax)
        
        scale_length = 50.0  
        bar_start_x = xmax - ((xmax - xmin) * 0.05) - scale_length
        bar_y = ymin + ((ymax - ymin) * 0.05)
        tick_h = (ymax - ymin) * 0.015
        
        ax_map.plot([bar_start_x, bar_start_x + scale_length], [bar_y, bar_y], color='black', linewidth=3.5, zorder=10, solid_capstyle='butt')
        ax_map.plot([bar_start_x, bar_start_x], [bar_y - tick_h, bar_y + tick_h], color='black', linewidth=2, zorder=10)
        ax_map.plot([bar_start_x + scale_length, bar_start_x + scale_length], [bar_y - tick_h, bar_y + tick_h], color='black', linewidth=2, zorder=10)
        ax_map.text(bar_start_x + (scale_length / 2), bar_y + (tick_h * 1.5), f"{int(scale_length)} m", 
                    ha='center', va='bottom', fontsize=11, fontweight='bold', color='black', zorder=10,
                    path_effects=[pe.Stroke(linewidth=3, foreground='white'), pe.Normal()])

        ax_map.set_aspect("equal", adjustable="box")
        ax_map.set_xticks([])
        ax_map.set_yticks([])
        cx.add_basemap(ax_map, source=cx.providers.CartoDB.VoyagerNoLabels, crs="EPSG:3857")
        
        handles, labels = ax_map.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        leg1 = ax_map.legend(by_label.values(), by_label.keys(), loc='upper right', fontsize=11, framealpha=0.9, edgecolor='#DDDDDD')
        ax_map.add_artist(leg1) 
        
        if seen_fail_types:
            fail_handles = []
            for ft in sorted(list(seen_fail_types)):
                h = Line2D([0], [0], marker='X', color='w', markerfacecolor=FAIL_COLORS[ft], 
                           markeredgecolor='white', markersize=10, label=FAIL_LABELS[ft])
                fail_handles.append(h)
            ax_map.legend(handles=fail_handles, loc='upper left', fontsize=10, title="Failure Types", 
                          title_fontproperties={'weight':'bold'}, framealpha=0.9, edgecolor='#DDDDDD')
        
        fig_map.tight_layout()
        fig_map.savefig(OUTPUT_DIR / f"MAP_Weather_{weather_cat.capitalize()}.pdf", bbox_inches='tight')
        plt.close(fig_map)

        # --- MAP FORMATTING & SAVING (ZOOM MAP) ---        
        if zoom_target_x is not None:
            zoom_radius = 30.0
            z_xmin = zoom_target_x - zoom_radius
            z_xmax = zoom_target_x + zoom_radius
            z_ymin = zoom_target_y - zoom_radius
            z_ymax = zoom_target_y + zoom_radius
            
            ax_zoom.set_xlim(z_xmin, z_xmax)
            ax_zoom.set_ylim(z_ymin, z_ymax)
            
            try:
                cx.add_basemap(ax_zoom, source=cx.providers.CartoDB.VoyagerNoLabels, crs="EPSG:3857", zoom=19)
            except Exception as e:
                print(f"Warning: Failed to fetch high-res tiles (zoom=19): {e}")
                cx.add_basemap(ax_zoom, source=cx.providers.CartoDB.VoyagerNoLabels, crs="EPSG:3857")
            
            z_scale_length = 10.0 
            
            z_bar_start_x = z_xmax - ((z_xmax - z_xmin) * 0.05) - z_scale_length
            z_bar_y = z_ymin + ((z_ymax - z_ymin) * 0.05)
            z_tick_h = (z_ymax - z_ymin) * 0.015
            
            ax_zoom.plot([z_bar_start_x, z_bar_start_x + z_scale_length], [z_bar_y, z_bar_y], color='black', linewidth=3.5, zorder=10, solid_capstyle='butt')
            ax_zoom.plot([z_bar_start_x, z_bar_start_x], [z_bar_y - z_tick_h, z_bar_y + z_tick_h], color='black', linewidth=2, zorder=10)
            ax_zoom.plot([z_bar_start_x + z_scale_length, z_bar_start_x + z_scale_length], [z_bar_y - z_tick_h, z_bar_y + z_tick_h], color='black', linewidth=2, zorder=10)
            ax_zoom.text(z_bar_start_x + (z_scale_length / 2), z_bar_y + (z_tick_h * 1.5), f"{int(z_scale_length)} m", 
                         ha='center', va='bottom', fontsize=11, fontweight='bold', color='black', zorder=10,
                         path_effects=[pe.Stroke(linewidth=3, foreground='white'), pe.Normal()])

            ax_zoom.set_aspect("equal", adjustable="box")
            ax_zoom.set_xticks([])
            ax_zoom.set_yticks([])
            
            z_handles, z_labels = ax_zoom.get_legend_handles_labels()
            z_by_label = dict(zip(z_labels, z_handles))
            z_leg1 = ax_zoom.legend(z_by_label.values(), z_by_label.keys(), loc='upper right', fontsize=11, framealpha=0.9, edgecolor='#DDDDDD')
            ax_zoom.add_artist(z_leg1)
            
            if seen_fail_types:
                ax_zoom.legend(handles=fail_handles, loc='upper left', fontsize=10, title="Failure Types", 
                               title_fontproperties={'weight':'bold'}, framealpha=0.9, edgecolor='#DDDDDD')
            
            fig_zoom.tight_layout()
            fig_zoom.savefig(OUTPUT_DIR / f"MAP_Weather_{weather_cat.capitalize()}_ZOOM.pdf", bbox_inches='tight')
        
        plt.close(fig_zoom) 

        # --- PRINT FAILURE BAG MAPPING FOR THESIS ---
        if fail_type_to_bag_map:
            print(f"\n[SCENARIO: {weather_cat.upper()}] Failure Type to Bag Name Mapping:")
            for ft in sorted(fail_type_to_bag_map.keys()):
                bags_str = ", ".join(fail_type_to_bag_map[ft])
                print(f"  {FAIL_LABELS[ft]} -> {bags_str}")
            print("-" * 50)

    print("\nPlotting complete! Main Maps and Zoom Maps generated.")

if __name__ == "__main__":
    main()