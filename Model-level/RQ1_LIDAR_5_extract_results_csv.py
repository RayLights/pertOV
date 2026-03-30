import os
import json
import glob
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

# ==========================================
#            CONFIGURATION
# ==========================================
BASELINE_DIR = "replication/Model-level/generated_data/LIDAR_detections_output_nominal"
PRED_ROOT = "replication/Model-level/generated_data/LIDAR_detections_output_perturbed"
OUTPUT_CSV = "replication/Model-level/generated_data/awmini_results.csv"
MATCH_THRESHOLD = 2.0

# ==========================================
#            HELPER FUNCTIONS
# ==========================================
def load_centers(filepath):
    if not os.path.exists(filepath):
        return np.empty((0, 2))
    with open(filepath, "r") as f:
        data = json.load(f)
    cars = data.get("cars", [])
    return np.array([[c["x"], c["y"]] for c in cars])

def evaluate_frame(base_centers, pred_centers, threshold):
    if len(base_centers) == 0 or len(pred_centers) == 0:
        return 0, len(base_centers), len(pred_centers), []

    distances = cdist(base_centers, pred_centers, metric="euclidean")
    tp = 0
    matched_preds = set()
    displacement_errors = []

    for base_idx in range(len(base_centers)):
        closest_pred_idx = np.argmin(distances[base_idx])
        min_dist = distances[base_idx, closest_pred_idx]

        if min_dist <= threshold and closest_pred_idx not in matched_preds:
            tp += 1
            matched_preds.add(closest_pred_idx)
            displacement_errors.append(min_dist)

    fn = len(base_centers) - tp
    fp = len(pred_centers) - len(matched_preds)
    return tp, fn, fp, displacement_errors

def compute_nominal_summary(baseline_dir):
    """
    Creates one nominal row:
    - Baseline_Cars = total detections in the nominal run
    - Retained_Cars (TP) = total nominal detections
    - Missed_Cars (FN) = 0
    - Ghost_Cars (FP) = 0
    - Avg_Displacement_Error = 0
    - Retention Rate (%) = 100
    """
    baseline_files = glob.glob(os.path.join(baseline_dir, "*.json"))
    total_base = 0

    for base_file in baseline_files:
        base_centers = load_centers(base_file)
        total_base += len(base_centers)

    return {
        "Perturbation": "nominal",
        "Intensity": 0,
        "Baseline_Cars": total_base,
        "Retained_Cars (TP)": total_base,
        "Missed_Cars (FN)": 0,
        "Ghost_Cars (FP)": 0,
        "Avg_Displacement_Error": 0.0,
        "Retention Rate (%)": 100.0,
    }

# ==========================================
#            MAIN LOOP
# ==========================================
def main():
    print(f"📊 Starting Relative Evaluation (Threshold: {MATCH_THRESHOLD}m)")

    if not os.path.exists(BASELINE_DIR):
        print(f"⚠️ ERROR: Baseline directory '{BASELINE_DIR}' not found!")
        return

    if not os.path.exists(PRED_ROOT):
        print(f"⚠️ ERROR: Perturbation directory '{PRED_ROOT}' not found!")
        return

    results = []

    # ------------------------------------------
    # Add nominal baseline row first
    # ------------------------------------------
    nominal_row = compute_nominal_summary(BASELINE_DIR)
    results.append(nominal_row)
    print(
        f"[nominal | Int 0] Retention: {nominal_row['Retention Rate (%)']:.1f}% | "
        f"ADE: {nominal_row['Avg_Displacement_Error']:.3f}m | "
        f"Baseline cars: {nominal_row['Baseline_Cars']}"
    )

    # ------------------------------------------
    # Evaluate perturbations
    # ------------------------------------------
    perturbations = [
        d for d in os.listdir(PRED_ROOT)
        if os.path.isdir(os.path.join(PRED_ROOT, d))
    ]

    for pert_name in perturbations:
        pert_path = os.path.join(PRED_ROOT, pert_name)
        intensities = [
            d for d in os.listdir(pert_path)
            if os.path.isdir(os.path.join(pert_path, d))
        ]

        for intensity_str in intensities:
            all_displacements = []
            intensity_val = int(intensity_str.split("_")[-1])
            json_files = glob.glob(os.path.join(pert_path, intensity_str, "*.json"))

            total_tp, total_fn, total_fp, total_base = 0, 0, 0, 0

            for json_file in json_files:
                frame_id = os.path.basename(json_file).replace("_detections.json", "")
                base_file = os.path.join(BASELINE_DIR, f"{frame_id}_detections.json")

                base_centers = load_centers(base_file)
                pred_centers = load_centers(json_file)

                tp, fn, fp, frame_dist = evaluate_frame(
                    base_centers, pred_centers, MATCH_THRESHOLD
                )

                all_displacements.extend(frame_dist)
                total_base += len(base_centers)
                total_tp += tp
                total_fn += fn
                total_fp += fp

            retention_rate = (total_tp / total_base * 100) if total_base > 0 else 0.0
            avg_ade = np.mean(all_displacements) if all_displacements else 0.0

            results.append({
                "Perturbation": pert_name,
                "Intensity": intensity_val,
                "Baseline_Cars": total_base,
                "Retained_Cars (TP)": total_tp,
                "Missed_Cars (FN)": total_fn,
                "Ghost_Cars (FP)": total_fp,
                "Avg_Displacement_Error": round(avg_ade, 4),
                "Retention Rate (%)": round(retention_rate, 2),
            })

            print(
                f"[{pert_name} | Int {intensity_val}] "
                f"Retention: {retention_rate:.1f}% | ADE: {avg_ade:.3f}m"
            )

    # Save to CSV
    if results:
        df = pd.DataFrame(results)

        # Put nominal first, then the rest sorted normally
        nominal_df = df[df["Perturbation"] == "nominal"]
        perturbed_df = df[df["Perturbation"] != "nominal"].sort_values(
            by=["Perturbation", "Intensity"]
        )
        df = pd.concat([nominal_df, perturbed_df], ignore_index=True)

        df.to_csv(OUTPUT_CSV, index=False)
        print(f"\n✅ Evaluation complete! Results saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()