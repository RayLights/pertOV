import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches  
import matplotlib.cm as cm
import contextily as cx
from pathlib import Path
import matplotlib.patheffects as pe
import re
from shapely.geometry import LineString
from shapely.ops import unary_union
import geopandas as gpd

# ------------------- USER SETTINGS -------------------
INPUT_CSV = Path("On-vehicle/rq3/FINAL_perturbations_trajectories_and_nonft_nominal.csv")
OUTPUT_DIR = Path("replication/rq3-On-vehicle/RQ3_plots")
os.makedirs(os.path.dirname(OUTPUT_DIR), exist_ok=True)
BUFFER_M = 50

# --- Independent Box Dimensions & Rotation ---
START_BOX_WIDTH_M = 40   
START_BOX_HEIGHT_M = 15  
START_BOX_ANGLE_DEG = -30    

END_BOX_LENGTH_M = 40   
END_BOX_WIDTH_M = 15     

# 1. EXPLICIT NOMINAL BAG NAMES
# The primary baseline MUST be the first item in this list.
ALL_NOMINAL_BAGS = [
    "nominal",
    "NONFT_success_nominal_1",
    "NONFT_success_nominal_2",
    "NONFT_success_nominal_3"
]

SLUG_MAP = {
        # A: Noise
        'gaussian_noise': 'A-I', 'poisson_noise': 'A-II', 'impulse_noise': 'A-III', 
        'jpeg_filter': 'A-IV', 'speckle_noise_filter': 'A-V',
        # B: Blur & Focus
        'defocus_blur': 'B-I', 'motion_blur': 'B-II', 'zoom_blur': 'B-III', 
        'gaussian_blur': 'B-IV', 'low_pass_filter': 'B-V', 'high_pass_filter': 'B-VI',
        # C: Weather
        'frost_filter': 'C-I-frost', 'glass_blur': 'C-I-glass',
        'snow_filter': 'C-II-filt', 'dynamic_snow_filter': 'C-II-dyn',
        'fog_filter': 'C-III-filt', 'fog_mapping': 'C-III-map',
        'increase_brightness': 'C-IV-inc', 'decrease_brightness': 'C-IV-dec',
        'contrast': 'C-V',
        'dynamic_rain_filter': 'C-VI-dyn', 'dynamic_raindrop_filter': 'C-VI-drop',
        'dynamic_lightning_filter': 'C-VII-dyn',
        'dynamic_smoke_filter': 'C-VIII-dyn',
        'dynamic_sun_filter': 'C-IX-dyn',
        # D: Distortion
        'elastic': 'D-I', 'pixelate': 'D-II', 'sample_pairing_filter': 'D-III', 'sharpen_filter': 'D-IV',
        # E: Affine
        'shear_image': 'E-I', 'scale_image': 'E-II', 'translate_image': 'E-III', 
        'rotate_image': 'E-IV', 'reflection_filter': 'E-V',
        # F: Graphic Patterns
        'splatter_mapping': 'F-I', 'dotted_lines_mapping': 'F-II', 'zigzag_mapping': 'F-III', 
        'canny_edges_mapping': 'F-IV', 'cutout_filter': 'F-V',
        'dynamic_object_overlay': 'F-VI-dyn','object_overlay': 'F-VII',
        # G: Color & Tone
        'false_color_filter': 'G-I', 'phase_scrambling': 'G-II', 'histogram_equalisation': 'G-III', 
        'white_balance_filter': 'G-IV', 'grayscale_filter': 'G-V', 
        'saturation_filter': 'G-VI-inc', 'saturation_decrease_filter': 'G-VI-dec', 'posterize_filter': 'G-VII'
}
# -----------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    
    # Fix the mixed datatypes causing the Numpy errors
    df["x_mercator"] = pd.to_numeric(df["x_mercator"], errors="coerce")
    df["y_mercator"] = pd.to_numeric(df["y_mercator"], errors="coerce")
    
    # 1. Isolate only the exact runs specified in ALL_NOMINAL_BAGS
    nom_df = df[df["bag_name"].isin(ALL_NOMINAL_BAGS)].copy()
    if nom_df.empty:
        raise ValueError(f"Could not find any data for the nominal bags specified: {ALL_NOMINAL_BAGS}")
        
    # Store all nominal points to calculate map boundaries later
    all_ref_xm = []
    all_ref_ym = []
    
    # Store nominal lines for polygon buffer
    nominal_lines = []

    # Extract primary nominal trajectory for Start/End boxes
    primary_nom_bag = ALL_NOMINAL_BAGS[0]
    primary_nom_df = nom_df[nom_df["bag_name"] == primary_nom_bag]
    
    if primary_nom_df.empty:
        raise ValueError(f"Primary bag '{primary_nom_bag}' not found in CSV!")

    ref_xm = primary_nom_df["x_mercator"].dropna().values
    ref_ym = primary_nom_df["y_mercator"].dropna().values

    # Pre-calculate Box geometries once so they can be reused across all plots
    idx_back = min(10, len(ref_xm) - 1) 
    dx = ref_xm[-1] - ref_xm[-idx_back]
    dy = ref_ym[-1] - ref_ym[-idx_back]
    auto_angle_deg = np.degrees(np.arctan2(dy, dx))
    
    shift_back_m = (END_BOX_LENGTH_M / 2) - 10 
    center_x = ref_xm[-1] - shift_back_m * np.cos(np.radians(auto_angle_deg))
    center_y = ref_ym[-1] - shift_back_m * np.sin(np.radians(auto_angle_deg))

    def create_start_box():
        return patches.Rectangle(
            (ref_xm[0] - START_BOX_WIDTH_M/2, ref_ym[0] - START_BOX_HEIGHT_M/2), 
            START_BOX_WIDTH_M, START_BOX_HEIGHT_M, angle=START_BOX_ANGLE_DEG, rotation_point='center',
            facecolor='#42A5F5', edgecolor='#1565C0', linewidth=1.5, linestyle='--', alpha=0.25, zorder=1)

    def create_end_box():
        return patches.Rectangle(
            (center_x - END_BOX_LENGTH_M / 2, center_y - END_BOX_WIDTH_M / 2), 
            END_BOX_LENGTH_M, END_BOX_WIDTH_M, angle=auto_angle_deg, rotation_point='center',
            facecolor='#EF5350', edgecolor='#C62828', linewidth=1.5, linestyle='--', alpha=0.25, zorder=1)

    # Process all nominal lines
    for bag in ALL_NOMINAL_BAGS:
        bag_df = nom_df[nom_df["bag_name"] == bag]
        if bag_df.empty:
             print(f"Warning: Nominal bag {bag} found no data.")
             continue

        bxm = bag_df["x_mercator"].values
        bym = bag_df["y_mercator"].values
        valid_mask = ~np.isnan(bxm) & ~np.isnan(bym)
        bxm = bxm[valid_mask]
        bym = bym[valid_mask]
        
        if len(bxm) > 1:
            all_ref_xm.extend(bxm)
            all_ref_ym.extend(bym)
            line = LineString(np.c_[bxm, bym])
            nominal_lines.append(line)

    # ---------------------------------------------------------
    # Morphological Closing for Valid Driving Area
    # ---------------------------------------------------------
    merged_lines = unary_union(nominal_lines)
    
    # Expand by 5.0m to guarantee all gaps between the tracks are filled, 
    # then shrink by 4.9m to snap to the outer envelope, leaving a 0.1m visible border.
    valid_driving_area = merged_lines.buffer(5.0, cap_style=1, join_style=1).buffer(-4.9, cap_style=1, join_style=1)

    # ---------------------------------------------------------
    # CREATE STANDALONE NOMINAL MAP
    # ---------------------------------------------------------
    print("Plotting Nominal Baseline Map...")
    fig_nom, ax_nom = plt.subplots(figsize=(10, 8))
    
    # Plot the full driving area polygon
    gpd.GeoSeries([valid_driving_area]).plot(ax=ax_nom, facecolor='#2E7D32', alpha=0.2, edgecolor='#2E7D32', linewidth=1.0, linestyle='--', zorder=1)
    ax_nom.plot([], [], color='#2E7D32', linewidth=1.0, linestyle='--', alpha=0.6, label="Valid Driving Area")

    # Plot all 4 nominal trajectories
    """
    for j, bag in enumerate(ALL_NOMINAL_BAGS):
        bag_df = nom_df[nom_df["bag_name"] == bag]
        if bag_df.empty: continue
        bxm = bag_df["x_mercator"].values
        bym = bag_df["y_mercator"].values
        
        if bag == ALL_NOMINAL_BAGS[0]:
            label = "Primary Nominal Path"
            color = "#1B5E20"  # Darker green for primary
            alpha = 0.9
            lw = 1.5
        else:
            # Assign label only to the first secondary path so it appears in the legend exactly once
            label = "Secondary Nominal Paths" if j == 1 else "_nolegend_"
            color = "#4CAF50"  # Lighter green for secondary
            alpha = 0.7
            lw = 1.0
            
        ax_nom.plot(bxm, bym, linewidth=lw, color=color, zorder=2, alpha=alpha, label=label,
                    path_effects=[pe.Stroke(linewidth=0.5, foreground='white'), pe.Normal()])

    Removed the nominal line plots from the map as per feedback, since they were cluttering the visualization and the valid driving area polygon already conveys the necessary information about the nominal paths. The code is retained here in case we want to reintroduce it later for a different style of visualization.
    """
    # Add Boxes
    ax_nom.add_patch(create_start_box())
    ax_nom.add_patch(create_end_box())

    # Map Formatting
    if all_ref_xm and all_ref_ym:
        xmin, xmax = np.nanmin(all_ref_xm) - BUFFER_M, np.nanmax(all_ref_xm) + BUFFER_M
        ymin, ymax = np.nanmin(all_ref_ym) - BUFFER_M, np.nanmax(all_ref_ym) + BUFFER_M
        ax_nom.set_xlim(xmin, xmax)
        ax_nom.set_ylim(ymin, ymax)
    
    # Scale Bar
    scale_length = 50.0  
    bar_start_x = xmax - ((xmax - xmin) * 0.05) - scale_length
    bar_y = ymin + ((ymax - ymin) * 0.05)
    tick_h = (ymax - ymin) * 0.015
    ax_nom.plot([bar_start_x, bar_start_x + scale_length], [bar_y, bar_y], color='black', linewidth=3.5, zorder=10, solid_capstyle='butt')
    ax_nom.plot([bar_start_x, bar_start_x], [bar_y - tick_h, bar_y + tick_h], color='black', linewidth=2, zorder=10)
    ax_nom.plot([bar_start_x + scale_length, bar_start_x + scale_length], [bar_y - tick_h, bar_y + tick_h], color='black', linewidth=2, zorder=10)
    ax_nom.text(bar_start_x + (scale_length / 2), bar_y + (tick_h * 1.5), f"{int(scale_length)} m", 
                ha='center', va='bottom', fontsize=11, fontweight='bold', color='black', zorder=10,
                path_effects=[pe.Stroke(linewidth=3, foreground='white'), pe.Normal()])

    ax_nom.set_aspect("equal", adjustable="box")
    ax_nom.set_xticks([])
    ax_nom.set_yticks([])
    cx.add_basemap(ax_nom, source=cx.providers.CartoDB.VoyagerNoLabels, crs="EPSG:3857", zoom=18)
    
    handles, labels = ax_nom.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    legend = ax_nom.legend(by_label.values(), by_label.keys(), loc='upper left', ncol=1, fontsize=10, framealpha=0.85, edgecolor='#DDDDDD')
    legend.get_frame().set_boxstyle('Round', pad=0.5, rounding_size=0.2)
    
    fig_nom.tight_layout()
    fig_nom.savefig(OUTPUT_DIR / "MAP_00_Nominal_Baseline.pdf", bbox_inches='tight')
    plt.close(fig_nom)
    print(f"-> Saved Nominal map to {OUTPUT_DIR / 'MAP_00_Nominal_Baseline.pdf'}\n")

    # ---------------------------------------------------------
    # PROCESS PERTURBATION RUNS
    # ---------------------------------------------------------
    other_df = df[~df["bag_name"].isin(ALL_NOMINAL_BAGS)].copy()
    unique_bags = other_df["bag_name"].unique()
    
    bags_by_pert = {}
    for bag_name in unique_bags:
        p_name = re.sub(r'(?:_int_|_)\d+$', '', bag_name)
        if p_name not in bags_by_pert:
            bags_by_pert[p_name] = []
        bags_by_pert[p_name].append(bag_name)

    for p_name, bag_names in bags_by_pert.items():
        print(f"Plotting Map: {p_name}...")
        bag_names.sort()
        n_intensities = len(bag_names)
        
        thesis_code = SLUG_MAP.get(p_name, "")
        
        fig_map, ax_map = plt.subplots(figsize=(10, 8))
        fig_zoom, ax_zoom = plt.subplots(figsize=(8, 8))
        zoom_target_x = None
        zoom_target_y = None
        
        # Plot full driving area polygon ONLY (removed the nominal line loop)
        for ax in [ax_map, ax_zoom]:
            gpd.GeoSeries([valid_driving_area]).plot(ax=ax, facecolor='#2E7D32', alpha=0.2, edgecolor='#2E7D32', linewidth=1.0, linestyle='--', zorder=1)
        ax_map.plot([], [], color='#2E7D32', linewidth=1.0, linestyle='--', alpha=0.6, label="Valid Driving Area")
        
        # Map Boxes
        ax_map.add_patch(create_start_box())
        ax_map.add_patch(create_end_box())
        ax_zoom.add_patch(create_start_box())
        ax_zoom.add_patch(create_end_box())

        # Colors for the different intensity trajectories
        colors = cm.plasma(np.linspace(0, 0.75, n_intensities)) 
        alphas = np.linspace(0.95, 0.55, n_intensities)
        
        plot_x_vals = list(all_ref_xm)
        plot_y_vals = list(all_ref_ym)

        for i, bag_name in enumerate(bag_names):
            bag_data = other_df[other_df["bag_name"] == bag_name]
            xm = bag_data["x_mercator"].values
            ym = bag_data["y_mercator"].values
            
            plot_x_vals.extend(xm[~np.isnan(xm)])
            plot_y_vals.extend(ym[~np.isnan(ym)])
            
            intensity_color = colors[i]
            current_alpha = alphas[i]

            intensity_match = re.search(r'\d+$', bag_name)
            intensity_val = intensity_match.group(0) if intensity_match else "1"
            traj_label = f"Intensity {intensity_val}"

            if "fail_segment" in bag_data.columns:
                fail_segment_val = str(bag_data["fail_segment"].iloc[0]).strip()
                completed = (fail_segment_val == "Success")
            else:
                dist_to_finish = np.hypot(xm[-1] - ref_xm[-1], ym[-1] - ref_ym[-1]) if len(xm) > 0 else 999
                completed = bool(dist_to_finish <= 60.0)

            # --- MAP PLOTTING ---
            for ax in [ax_map, ax_zoom]:
                ax.plot(xm, ym, 
                            linewidth=1.2, color=intensity_color, alpha=current_alpha, zorder=3, label=traj_label,
                            path_effects=[pe.Stroke(linewidth=0.5, foreground='white', alpha=0.7), pe.Normal()])
            
            # Failure markers
            if not completed and len(xm) > 0:
                for ax in [ax_map, ax_zoom]:
                    ax.plot(xm[-1], ym[-1], marker='X', color=intensity_color, markeredgecolor='white', 
                                markeredgewidth=1.0, markersize=8, zorder=4)
                
                if zoom_target_x is None:
                    zoom_target_x = xm[-1]
                    zoom_target_y = ym[-1]
            else: 
                for ax in [ax_map, ax_zoom]:
                    ax.plot(xm[-1], ym[-1], marker='o', color=intensity_color, 
                                linestyle='None', markeredgecolor='white', markeredgewidth=0.8, markersize=6, zorder=5)

        # --- MAP FORMATTING & SAVING (MAIN MAP) ---
        if plot_x_vals and plot_y_vals:
            xmin, xmax = np.nanmin(plot_x_vals) - BUFFER_M, np.nanmax(plot_x_vals) + BUFFER_M
            ymin, ymax = np.nanmin(plot_y_vals) - BUFFER_M, np.nanmax(plot_y_vals) + BUFFER_M
            ax_map.set_xlim(xmin, xmax)
            ax_map.set_ylim(ymin, ymax)
        
        # Scale Bar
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
        cx.add_basemap(ax_map, source=cx.providers.CartoDB.VoyagerNoLabels, crs="EPSG:3857", zoom=18)
        
        handles, labels = ax_map.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        legend = ax_map.legend(by_label.values(), by_label.keys(), loc='upper left', ncol=2, fontsize=10, framealpha=0.85, edgecolor='#DDDDDD')
        legend.get_frame().set_boxstyle('Round', pad=0.5, rounding_size=0.2)
        
        fig_map.tight_layout()
        map_out_name = f"MAP_{thesis_code}_{p_name}.pdf" if thesis_code else f"MAP_{p_name}.pdf"
        fig_map.savefig(OUTPUT_DIR / map_out_name, bbox_inches='tight')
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
            z_leg1 = ax_zoom.legend(z_by_label.values(), z_by_label.keys(), loc='upper left', ncol=2, fontsize=10, framealpha=0.9, edgecolor='#DDDDDD')
            z_leg1.get_frame().set_boxstyle('Round', pad=0.5, rounding_size=0.2)
            ax_zoom.add_artist(z_leg1)
            
            fig_zoom.tight_layout()
            zoom_out_name = f"MAP_{thesis_code}_{p_name}_ZOOM.pdf" if thesis_code else f"MAP_{p_name}_ZOOM.pdf"
            fig_zoom.savefig(OUTPUT_DIR / zoom_out_name, bbox_inches='tight')
        
        plt.close(fig_zoom)

    print("All maps generated successfully!")

if __name__ == "__main__":
    main()