import re
import pandas as pd
import numpy as np

INPUT_CSV = "On-vehicle/rq3/generated_data/RQ3_LIDAR_failures.csv"
OUTPUT_CSV = "On-vehicle/rq3/generated_data/RQ3_LIDAR_failures_paper_names.csv"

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
    "spatial_alignment_noise": "L-F_IV",
}


def parse_name_and_intensity(name: str):
    """
    Examples:
      fast_snow_2              -> (fast_snow, 2)
      cutout_bbox_int_3        -> (cutout_bbox, 3)
      simulate_fog_intensity_4 -> (simulate_fog, 4)
      lidar_inject_ghost_points -> (lidar_inject_ghost_points, None)
      nominal                  -> (nominal, None)
    """
    if pd.isna(name):
        return None, None

    name = str(name).strip()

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


def first_existing_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def main():
    df = pd.read_csv(INPUT_CSV)
    df = df.copy()

    pert_col = first_existing_column(df, ["Perturbation", "perturbation", "bag_name", "BagName"])
    int_col = first_existing_column(df, ["Intensity", "intensity"])
    fail_name_col = first_existing_column(df, ["FailureTypeName", "failuretypename"])
    fail_code_col = first_existing_column(df, ["FailureTypeCode", "failuretypecode"])

    if pert_col is None:
        raise KeyError(
            "Input failure CSV must contain one of: Perturbation, perturbation, bag_name, BagName"
        )

    if fail_code_col is None:
        raise KeyError("Input failure CSV must contain FailureTypeCode.")

    # If intensity is not already present, parse it from the perturbation-like string
    if int_col is None:
        parsed = df[pert_col].apply(parse_name_and_intensity)
        df["algorithm"] = parsed.apply(lambda x: x[0])
        df["Intensity"] = parsed.apply(lambda x: x[1])
    else:
        df["Intensity"] = pd.to_numeric(df[int_col], errors="coerce")
        df["algorithm"] = df[pert_col].astype(str).str.strip()

    # Preserve already-renamed LiDAR paper codes
    already_code_mask = df["algorithm"].astype(str).str.match(r"^L-[A-Z]_", na=False)

    mapped = df["algorithm"].map(slug_map)
    df["Perturbation"] = np.where(already_code_mask, df["algorithm"], mapped)

    # Report unmapped algorithms BEFORE dropping
    unmapped = sorted(
        df.loc[df["Perturbation"].isna(), "algorithm"].dropna().astype(str).unique().tolist()
    )
    if unmapped:
        print("Unmapped algorithms:")
        for x in unmapped:
            print(" -", x)

    # Clean up intensity
    df["Intensity"] = pd.to_numeric(df["Intensity"], errors="coerce")
    df = df.dropna(subset=["Perturbation", "Intensity"]).copy()
    df["Intensity"] = df["Intensity"].astype(int)

    # Optional: remove affine perturbations to match prior LiDAR filtering
    df = df[~df["Perturbation"].str.startswith("L-E_", na=False)].copy()

    # Keep only mapped rows
    df = df[df["Perturbation"].notna()].copy()

    # Standardize failure columns
    df["FailureTypeCode"] = df[fail_code_col].astype(str).str.strip()
    if fail_name_col is not None:
        df["FailureTypeName"] = df[fail_name_col].astype(str).str.strip()
    else:
        df["FailureTypeName"] = pd.NA

    preferred_cols = [
        "Perturbation",
        "Intensity",
        "FailureTypeName",
        "FailureTypeCode",
    ]
    other_cols = [c for c in df.columns if c not in preferred_cols]
    df = df[preferred_cols + other_cols]

    df = df.sort_values(
        ["Perturbation", "Intensity"],
        ascending=[True, True],
        na_position="last",
    )

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {OUTPUT_CSV}")


if __name__ == "__main__":
    main()