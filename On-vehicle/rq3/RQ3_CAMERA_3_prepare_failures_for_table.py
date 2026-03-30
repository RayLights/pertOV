import re
import pandas as pd

INPUT_CSV = "On-vehicle/rq3/generated_data/RQ3_CAMERA_failures.csv"
OUTPUT_CSV = "On-vehicle/rq3/generated_data/RQ3_CAMERA_failures_paper_names.csv"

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


def parse_name_and_intensity(name: str):
    """
    Examples:
      gaussian_noise_4          -> (gaussian_noise, 4)
      cutout_filter_int_3       -> (cutout_filter, 3)
      white_balance_intensity_4 -> (white_balance, 4)
      dynamic_object_overlay    -> (dynamic_object_overlay, None)
      nominal                   -> (nominal, None)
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

    df = df.copy()

    # If intensity is not already present, parse it out of the perturbation-like name
    if int_col is None:
        parsed = df[pert_col].apply(parse_name_and_intensity)
        df["algorithm"] = parsed.apply(lambda x: x[0])
        df["Intensity"] = parsed.apply(lambda x: x[1])
    else:
        df["Intensity"] = pd.to_numeric(df[int_col], errors="coerce")
        df["algorithm"] = df[pert_col].astype(str).str.strip()

    # If the input already has raw slugs in Perturbation, map them.
    # If it already has paper codes, this preserves them.
    already_code_mask = df["algorithm"].astype(str).str.match(r"^C(\(new\))?-[A-Z]_", na=False)

    mapped = df["algorithm"].map(slug_map)
    df["Perturbation"] = np.where(already_code_mask, df["algorithm"], mapped)

    # Clean up intensity
    df["Intensity"] = pd.to_numeric(df["Intensity"], errors="coerce")
    df = df.dropna(subset=["Perturbation", "Intensity"]).copy()
    df["Intensity"] = df["Intensity"].astype(int)

    # Optional: remove affine to match your other processing
    df = df[~df["Perturbation"].str.startswith("C-E_", na=False)].copy()

    # Report unmapped algorithms
    unmapped = sorted(
        df.loc[df["Perturbation"].isna(), "algorithm"].dropna().astype(str).unique().tolist()
    )
    if unmapped:
        print("Unmapped algorithms:")
        for x in unmapped:
            print(" -", x)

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
    import numpy as np
    main()