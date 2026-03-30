import os
import pandas as pd

INPUT_CSV = "replication/Model-level/generated_data/awmini_results.csv"
OUTPUT_CSV = "replication/Model-level/generated_data/LIDAR_results_paper_names.csv"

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
}

def main():
    df = pd.read_csv(INPUT_CSV)

    nominal_mask = df["Perturbation"].astype(str).str.lower().eq("nominal")

    df.loc[~nominal_mask, "Perturbation"] = (
        df.loc[~nominal_mask, "Perturbation"].map(slug_map).fillna("Unmapped")
    )

    df = df[df["Perturbation"] != "Unmapped"].copy()

    df = df.rename(columns={
        "Intensity": "intensity",
        "Baseline_Cars": "Baseline Detections",
        "Retention Rate (%)": "Detection Retention Rate",
        "Avg_Displacement_Error": "Average Displacement Error",
        "Missed_Cars (FN)": "Missed Detections",
        "Ghost_Cars (FP)": "Ghost Objects",
    })

    result = (
        df.groupby(["Perturbation", "intensity"], as_index=False)
          .agg({
              "Baseline Detections": "mean",
              "Detection Retention Rate": "mean",
              "Average Displacement Error": "mean",
              "Missed Detections": "mean",
              "Ghost Objects": "mean",
          })
    )

    nominal_result = result[result["Perturbation"].astype(str).str.lower().eq("nominal")].copy()
    perturbed_result = result[~result["Perturbation"].astype(str).str.lower().eq("nominal")].copy()

    perturbation_order = (
        perturbed_result.groupby("Perturbation")
                        .agg(
                            worst_retention=("Detection Retention Rate", "min"),
                            worst_displacement=("Average Displacement Error", "max"),
                            worst_missed=("Missed Detections", "max"),
                            worst_ghosts=("Ghost Objects", "max"),
                        )
                        .reset_index()
                        .sort_values(
                            ["worst_retention", "worst_displacement", "worst_missed", "worst_ghosts"],
                            ascending=[True, False, False, False]
                        )
    )

    perturbed_result = perturbed_result.merge(
        perturbation_order,
        on="Perturbation",
        how="left"
    )

    perturbed_result = perturbed_result.sort_values(
        [
            "worst_retention",
            "worst_displacement",
            "worst_missed",
            "worst_ghosts",
            "Perturbation",
            "Detection Retention Rate",
            "Average Displacement Error",
            "Missed Detections",
            "Ghost Objects",
            "intensity",
        ],
        ascending=[True, False, False, False, True, True, False, False, False, False]
    )

    perturbed_result = perturbed_result.drop(
        columns=["worst_retention", "worst_displacement", "worst_missed", "worst_ghosts"],
        errors="ignore"
    )

    result = pd.concat([nominal_result, perturbed_result], ignore_index=True)

    result = result[
        [
            "Perturbation",
            "intensity",
            "Baseline Detections",
            "Detection Retention Rate",
            "Average Displacement Error",
            "Missed Detections",
            "Ghost Objects",
        ]
    ]

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    result.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {OUTPUT_CSV}")

if __name__ == "__main__":
    main()