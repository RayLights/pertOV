import pandas as pd

INPUT_CSV = "replication/rq2-HiL/generated_data/image_benchmarks_actual_machine.csv"
OUTPUT_CSV = "replication/rq2-HiL/generated_data/CAMERA_benchmark_paper_names.csv"

slug_map = {
    # A: Noise
    "gaussian_noise": "C-A_I",
    "poisson_noise": "C-A_II",
    "impulse_noise": "C-A_III",
    "jpeg_filter": "C-A_IV",
    "speckle_noise_filter": "C-A_V",

    # B: Blur and Focus
    "defocus_blur": "C-B_I",
    "glass_blur": "C-B_II",
    "motion_blur": "C-B_III",
    "zoom_blur": "C-B_IV",
    "gaussian_blur": "C-B_V",
    "low_pass_filter": "C-B_VI",
    "high_pass_filter": "C-B_VII",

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
    "canny_edges_mapping": "C-F_IV",
    "cutout_filter": "C-F_V",
    "dynamic_object_overlay": "C-F_VI",
    "object_overlay": "C-F_VI",

    # G: Color and Tone
    "false_color_filter": "C-G_I",
    "phase_scrambling": "C-G_II",
    "histogram_equalisation": "C-G_III",
    "white_balance_filter": "C-G_IV",
    "grayscale_filter": "C-G_V",
    "saturation_filter": "C-G_VI",
    "saturation_decrease_filter": "C-G_VI",
    "posterize_filter": "C-G_VII",
}


def main():
    df = pd.read_csv(INPUT_CSV)

    # Drop static variants
    df = df[~df["algorithm"].str.contains("static", case=False, na=False)].copy()

    # Rename to paper perturbation codes
    df["Perturbation"] = df["algorithm"].map(slug_map)

    unmapped = sorted(df.loc[df["Perturbation"].isna(), "algorithm"].dropna().unique())
    if unmapped:
        print("Unmapped camera algorithms:")
        for x in unmapped:
            print(" -", x)

    df = df[df["Perturbation"].notna()].copy()

    # Exclude affine perturbations for RQ1, matching your earlier camera processing
    df = df[~df["Perturbation"].str.startswith("C-E_", na=False)].copy()

    # Keep a clean standardized schema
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