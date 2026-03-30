import pandas as pd

INPUT_CSV = "replication/rq2-HiL/generated_data/lidar_benchmarks_actual_machine.csv"
OUTPUT_CSV = "replication/rq2-HiL/generated_data/LIDAR_benchmark_paper_names.csv"

# Verify / adjust this map to match your LiDAR taxonomy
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
    "spatial_alignment_noise": "L-F_IV",
}


def main():
    df = pd.read_csv(INPUT_CSV)

    df["Perturbation"] = df["algorithm"].map(slug_map)

    unmapped = sorted(df.loc[df["Perturbation"].isna(), "algorithm"].dropna().unique())
    if unmapped:
        print("Unmapped LiDAR algorithms:")
        for x in unmapped:
            print(" -", x)

    df = df[df["Perturbation"].notna()].copy()

    df = df.rename(columns={
        "intensity": "Intensity",
        "avg_pert_time_ms": "Average processing latency per frame (ms)",
        "max_pert_time_ms": "Maximum processing latency (ms)",
        "avg_total_time_ms": "Average end-to-end latency (ms)",
        "max_total_time_ms": "Maximum end-to-end latency (ms)",
    })

    df["ROS node overhead (ms)"] = (
        df["Average end-to-end latency (ms)"] - df["Average processing latency per frame (ms)"]
    )

    df = df.sort_values(
        ["Perturbation", "Intensity"],
        ascending=[True, True]
    )

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {OUTPUT_CSV}")


if __name__ == "__main__":
    main()