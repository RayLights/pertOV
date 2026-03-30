import pandas as pd
import re

INPUT_CSV = "On-vehicle/rq3/generated_data/RQ3_LIDAR_trajectories_export.csv"
OUTPUT_CSV = "On-vehicle/rq3/generated_data/RQ3_LIDAR_trajectories_export_paper_names.csv"

slug_map = {
    # A: Weather and Environment
    "fast_snow": "L-A_IV",
    "snow_sim": "L-A_I",
    "simulate_snow": "L-A_II",
    "simulate_snow_sweep": "L-A_III",

    "fast_rain": "L-A_VI",
    "rain_sim": "L-A_V",

    "fast_fog": "L-A_IX",
    "fog_sim": "L-A_VII",
    "simulate_fog": "L-A_VIII",

    "scene_glare_noise": "L-A_X",

    # B: Sensor and Field-of-View Artifacts
    "density_dec_global": "L-B_I",
    "pointsreducing": "L-B_II",
    "points_reducing": "L-B_II",

    "reduce_LiDAR_beamsV2": "L-B_III",
    "reduce_LiDAR_beams": "L-B_III",

    "cutout_bbox": "L-B_IV",

    "lidar_crosstalk_noise": "L-B_V",
    "fov_filter": "L-B_VI",

    # C: Global Noise Perturbations
    "gaussian_noise_lidar": "L-C_I",
    "uniform_noise": "L-C_II",
    "impulse_noise_lidar": "L-C_III",

    # D: Local Corruptions
    "density_dec_bbox": "L-D_I",
    "cutout_local": "L-D_II",
    "gaussian_noise_bbox": "L-D_III",
    "uniform_noise_bbox": "L-D_IV",
    "impulse_noise_bbox": "L-D_V",

    # E: Affine Transformations
    "shear_bbox": "L-E_I",
    "scale_bbox": "L-E_II",
    "rotation_bbox": "L-E_III",

    # F: Motion and Alignment Perturbations
    "pts_motion": "L-F_I",
    "moving_noise_bbox": "L-F_II",
    "lidar_inject_ghost_points": "L-F_III",
    "transform_points": "L-F_IV",
}


def parse_bag_name(name: str):
    """
    Examples:
      fast_snow_4              -> (fast_snow, 4)
      cutout_bbox_int_3        -> (cutout_bbox, 3)
      nominal                  -> (nominal, 0)
    """
    if pd.isna(name):
        return None, None

    name = str(name).strip()

    if name.lower() == "nominal":
        return "nominal", 0

    patterns = [
        r"^(.*)_intensity_(\d+)$",
        r"^(.*)_int_(\d+)$",
        r"^(.*)_(\d+)$",
    ]

    for pattern in patterns:
        m = re.match(pattern, name)
        if m:
            return m.group(1), int(m.group(2))

    return name, None


def main():
    df = pd.read_csv(INPUT_CSV)

    # Extract slug + intensity from bag_name
    parsed = df["bag_name"].apply(parse_bag_name)
    df["algorithm"] = parsed.apply(lambda x: x[0])
    df["Intensity"] = parsed.apply(lambda x: x[1])

    # Compute completion percentage if possible
    if {"completed_sectors", "total_sectors"}.issubset(df.columns):
        df["completion_pct"] = (df["completed_sectors"] / df["total_sectors"]) * 100
    elif "completion_pct" in df.columns:
        pass
    else:
        print("Warning: neither completed_sectors/total_sectors nor completion_pct found.")

    # Map to paper perturbation codes
    df["Perturbation"] = df["algorithm"].map(slug_map)

    # Handle nominal explicitly if present
    df.loc[df["algorithm"] == "nominal", "Perturbation"] = "Nominal"

    # Show unmapped algorithms
    unmapped = sorted(df.loc[df["Perturbation"].isna(), "algorithm"].dropna().unique())
    if unmapped:
        print("Unmapped algorithms:")
        for x in unmapped:
            print(" -", x)

    # Keep only mapped perturbations
    df = df[df["Perturbation"].notna()].copy()

    # Optional: exclude affine perturbations if you want to mirror earlier filtering
    # df = df[~df["Perturbation"].str.startswith("L-E_", na=False)].copy()

    # Reorder columns to match camera-style output structure
    preferred_cols = ["bag_name", "algorithm", "Perturbation", "Intensity", "completion_pct"]
    other_cols = [c for c in df.columns if c not in preferred_cols]
    df = df[preferred_cols + other_cols]

    # Sort like camera output
    df = df.sort_values(["Perturbation", "Intensity", "bag_name"], ascending=[True, True, True])

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {OUTPUT_CSV}")


if __name__ == "__main__":
    main()