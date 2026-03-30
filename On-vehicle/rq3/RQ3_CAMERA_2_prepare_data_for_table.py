import re
import pandas as pd

INPUT_CSV = "On-vehicle/rq3/generated_data/RQ3_CAMERA_trajectories_export.csv"
OUTPUT_CSV = "On-vehicle/rq3/generated_data/RQ3_CAMERA_trajectories_export_paper_names.csv"

slug_map = {
    # A: Noise
    "gaussian_noise": "C-A_I",
    "poisson_noise": "C-A_II",
    "impulse_noise": "C-A_III",
    "jpeg_filter": "C-A_IV",
    "speckle_noise_filter": "C-A_V",
    "speckle_noise": "C-A_V",

    # B: Blur and Focus
    "defocus_blur": "C-B_I",
    "glass_blur": "C-B_II",
    "motion_blur": "C-B_III",
    "zoom_blur": "C-B_IV",
    "gaussian_blur": "C-B_V",
    "low_pass_filter": "C-B_VI",
    "low_pass": "C-B_VI",
    "high_pass_filter": "C-B_VII",
    "highpass": "C-B_VII",

    # C: Weather and Illumination
    "frost_filter": "C-C_I",
    "snow_filter": "C-C_II",
    "fog_filter": "C-C_III",
    "fog_mapping": "C-C_III",
    "increase_brightness": "C-C_IV",
    "decrease_brightness": "C-C_V",
    "contrast": "C-C_VI",
    "dynamic_rain_filter": "C-C_VII",
    "procedural_rain_dynamic": "C-C_VII",
    "dynamic_raindrop_filter": "C-C_VIII",
    "dynamic_lightning_filter": "C-C_IX",
    "dynamic_smoke_filter": "C-C_X",
    "dynamic_sun_filter": "C-C_XI",
    "dynamic_snow_filter": "C-C_XII",

    # D: Distortion
    "elastic": "C-D_I",
    "pixelate": "C-D_II",
    "sample_pairing_filter": "C-D_III",
    "sharpen_filter": "C-D_IV",
    "sharpen": "C-D_IV",

    # E: Affine
    "shear_image": "C-E_I",
    "scale_image": "C-E_II",
    "translate_image": "C-E_III",
    "rotate_image": "C-E_IV",
    "reflection_filter": "C-E_V",

    # F: Graphic Patterns
    "splatter_mapping": "C-F_I",
    "dotted_lines_mapping": "C-F_II",
    "zigzag_mapping": "C-F_III",
    "zigzag": "C-F_III",
    "canny_edges_mapping": "C-F_IV",
    "cutout_filter": "C-F_V",
    "dynamic_object_overlay": "C-F_VI",
    "object_overlay": "C-F_VI",

    # G: Color and Tone
    "false_color_filter": "C-G_I",
    "phase_scrambling": "C-G_II",
    "histogram_equalisation": "C-G_III",
    "white_balance_filter": "C-G_IV",
    "white_balance": "C-G_IV",
    "grayscale_filter": "C-G_V",
    "greyscale": "C-G_V",
    "saturation_filter": "C-G_VI",
    "saturation_increase": "C-G_VI",
    "saturation_decrease_filter": "C-G_VI",
    "saturation_decrease": "C-G_VI",
    "posterize_filter": "C-G_VII",
    "posterize": "C-G_VII",
}


def parse_bag_name(name: str):
    """
    Examples:
      gaussian_noise_4              -> (gaussian_noise, 4)
      cutout_filter_int_3           -> (cutout_filter, 3)
      white_balance_intensity_4     -> (white_balance, 4)
      dynamic_object_overlay        -> (dynamic_object_overlay, None)
      nominal                       -> (nominal, None)
      NONFT_success_nominal_1       -> (NONFT_success_nominal, 1)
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


def is_nominal_like(algorithm, bag_name):
    a = str(algorithm).strip().lower() if pd.notna(algorithm) else ""
    b = str(bag_name).strip().lower() if pd.notna(bag_name) else ""
    return ("nominal" in a) or ("nominal" in b) or ("baseline" in a) or ("baseline" in b)


def main():
    df = pd.read_csv(INPUT_CSV)

    if "bag_name" not in df.columns:
        raise KeyError("Input CSV must contain a 'bag_name' column.")

    # Extract slug + intensity from bag_name
    parsed = df["bag_name"].apply(parse_bag_name)
    df["algorithm"] = parsed.apply(lambda x: x[0])
    df["Intensity"] = parsed.apply(lambda x: x[1])

    # Compute completion percentage if possible
    if {"completed_sectors", "total_sectors"}.issubset(df.columns):
        done = pd.to_numeric(df["completed_sectors"], errors="coerce")
        total = pd.to_numeric(df["total_sectors"], errors="coerce")
        df["completion_pct"] = (done / total) * 100.0
    elif "completion_pct" in df.columns:
        df["completion_pct"] = pd.to_numeric(df["completion_pct"], errors="coerce")
    else:
        df["completion_pct"] = pd.NA
        print("Warning: completed_sectors/total_sectors or completion_pct not found.")

    # Extract / standardize CTE
    cte_col = first_existing_column(df, [
        "mean_cross_track_error_m",
        "Mean cross-track error (m)",
        "cross_track_error_m",
        "cte_m",
    ])
    if cte_col is not None:
        df["avg_cte_m"] = pd.to_numeric(df[cte_col], errors="coerce")
        print(f"Using CTE column: {cte_col} -> avg_cte_m")
    else:
        df["avg_cte_m"] = pd.NA
        print("Warning: no CTE column found; avg_cte_m left empty.")

    # Optional: drop static variants if they ever appear
    df = df[~df["algorithm"].astype(str).str.contains("static", case=False, na=False)].copy()

    # Map to paper perturbation codes
    df["Perturbation"] = df["algorithm"].map(slug_map)

    # Preserve nominal / baseline rows explicitly
    nominal_mask = [
        is_nominal_like(alg, bag)
        for alg, bag in zip(df["algorithm"], df["bag_name"])
    ]
    df.loc[nominal_mask, "Perturbation"] = "nominal"

    # For nominal rows, normalize intensity to 0 when missing
    df.loc[df["Perturbation"] == "nominal", "Intensity"] = (
        pd.to_numeric(df.loc[df["Perturbation"] == "nominal", "Intensity"], errors="coerce")
        .fillna(0)
        .astype(int)
    )

    # Report unmapped algorithms
    unmapped = sorted(df.loc[df["Perturbation"].isna(), "algorithm"].dropna().unique())
    if unmapped:
        print("Unmapped algorithms:")
        for x in unmapped:
            print(" -", x)

    # Keep only mapped perturbations + rescued nominal rows
    df = df[df["Perturbation"].notna()].copy()

    # Exclude affine perturbations to match earlier processing
    df = df[~df["Perturbation"].str.startswith("C-E_", na=False)].copy()

    # Reorder columns
    preferred_cols = [
        "bag_name",
        "algorithm",
        "Perturbation",
        "Intensity",
        "completion_pct",
        "avg_cte_m",
    ]
    other_cols = [c for c in df.columns if c not in preferred_cols]
    df = df[preferred_cols + other_cols]

    # Sort output
    df = df.sort_values(
        ["Perturbation", "Intensity", "bag_name"],
        ascending=[True, True, True],
        na_position="last",
    )

    # Debug summary
    print("\nNominal rows kept:", int((df["Perturbation"] == "nominal").sum()))
    if (df["Perturbation"] == "nominal").any():
        print("Nominal bag names:")
        print(sorted(df.loc[df["Perturbation"] == "nominal", "bag_name"].astype(str).unique().tolist()))

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {OUTPUT_CSV}")


if __name__ == "__main__":
    main()