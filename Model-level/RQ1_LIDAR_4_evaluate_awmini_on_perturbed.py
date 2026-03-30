import os
import glob
import json
import math
import numpy as np
import cv2

# Try Intel sklearn first, then standard sklearn
try:
    from sklearnex.cluster import DBSCAN
    print("Using DBSCAN from Intel® Extension for Scikit-learn")
except ImportError:
    from sklearn.cluster import DBSCAN
    print("Using DBSCAN from Scikit-learn")

# ==========================================
# 1. CONFIGURATION
# ==========================================
PERTURBED_ROOT = 'replication/Model-level/generated_data/LIDAR_perturbed_data'
OUTPUT_ROOT = 'replication/Model-level/generated_data/LIDAR_detections_output_perturbed'

# Clustering settings
CLUSTER_EPSILON = 0.6
CLUSTER_MIN_SAMPLES = 4
CLUSTER_IN_2D = True

# Detection settings
MIN_CLUSTER_SIZE = 4
BOUNDING_BOX_TYPE = "min_area"   # "axis_aligned" or "min_area"
MAX_DETECTION_RANGE = 20.0

# Normalization
TARGET_GROUND_Z = -1.73

# Dummy confidence for clustering detector
DEFAULT_CONFIDENCE = 1.0

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def normalize_data(file_path):
    points = np.load(file_path).astype(np.float32)

    # Ensure Nx4
    if points.shape[1] == 3:
        points = np.hstack((points, np.zeros((len(points), 1), dtype=np.float32)))
    elif points.shape[1] > 4:
        points = points[:, :4]

    # Normalize intensity if needed
    if len(points) > 0 and points[:, 3].max() > 1.0:
        points[:, 3] /= 255.0

    # Ground normalization
    ground_level = np.percentile(points[:, 2], 5)
    z_shift = TARGET_GROUND_Z - ground_level
    if abs(z_shift) > 0.2:
        points[:, 2] += z_shift
    else:
        z_shift = 0.0

    return points, z_shift


def save_detections_json(cars, frame_id, filepath):
    data = {'frame_id': frame_id, 'source': 'lidar_local', 'cars': []}
    for i, car in enumerate(cars):
        box = car['box']
        data['cars'].append({
            'id': i + 1,
            'x': float(box[0]),
            'y': float(box[1]),
            'z': float(box[2]),
            'length': float(box[3]),
            'width': float(box[4]),
            'height': float(box[5]),
            'yaw': float(box[6]),
            'conf': float(car['score'])
        })
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def cluster_points(points_xyz):
    clustering_input = (
        np.ascontiguousarray(points_xyz[:, :2], dtype=np.float32)
        if CLUSTER_IN_2D else
        np.ascontiguousarray(points_xyz, dtype=np.float32)
    )

    clusterer = DBSCAN(
        eps=CLUSTER_EPSILON,
        min_samples=CLUSTER_MIN_SAMPLES,
        algorithm='auto'
    )
    labels = clusterer.fit_predict(clustering_input)
    return labels


def build_box_from_cluster(points3d):
    centroid_x, centroid_y, centroid_z = np.mean(points3d, axis=0)

    distance_xy = math.hypot(float(centroid_x), float(centroid_y))
    if distance_xy > MAX_DETECTION_RANGE:
        return None

    if len(points3d) < MIN_CLUSTER_SIZE:
        return None

    points2d = np.ascontiguousarray(points3d[:, :2].astype(np.float32))

    if BOUNDING_BOX_TYPE == 'axis_aligned':
        maxs = np.max(points3d, axis=0)
        mins = np.min(points3d, axis=0)

        dim_x, dim_y, dim_z = maxs - mins
        center_x, center_y, center_z = (maxs + mins) / 2.0
        heading = 0.0

    elif BOUNDING_BOX_TYPE == 'min_area':
        (center_x, center_y), (dim_x, dim_y), heading_angle = cv2.minAreaRect(points2d)
        heading = math.radians(float(heading_angle))

        z_points = points3d[:, 2]
        max_z = float(z_points.max())
        min_z = float(z_points.min())
        dim_z = max_z - min_z
        center_z = (max_z + min_z) / 2.0
    else:
        raise ValueError(f"Unsupported BOUNDING_BOX_TYPE: {BOUNDING_BOX_TYPE}")

    return np.array([
        float(center_x),
        float(center_y),
        float(center_z),
        float(dim_x),
        float(dim_y),
        float(dim_z),
        float(heading)
    ], dtype=np.float32)


def detect_clusters(points):
    """
    Input:
        points: Nx4 float32 array
    Output:
        list of dicts with {'box': [x,y,z,l,w,h,yaw], 'score': ...}
    """
    if len(points) == 0:
        return []

    points_xyz = points[:, :3]
    labels = cluster_points(points_xyz)

    valid_mask = labels != -1
    if not np.any(valid_mask):
        return []

    clustered_points = points_xyz[valid_mask]
    clustered_labels = labels[valid_mask]

    sort_idx = np.argsort(clustered_labels)
    sorted_points = clustered_points[sort_idx]
    sorted_labels = clustered_labels[sort_idx]

    unique_labels, label_starts, label_counts = np.unique(
        sorted_labels,
        return_index=True,
        return_counts=True
    )
    label_ends = label_starts + label_counts

    detections = []

    for label, start, end, count in zip(unique_labels, label_starts, label_ends, label_counts):
        if count < MIN_CLUSTER_SIZE:
            continue

        cluster_points3d = sorted_points[start:end]
        box = build_box_from_cluster(cluster_points3d)
        if box is None:
            continue

        detections.append({
            'box': box,
            'score': DEFAULT_CONFIDENCE
        })

    return detections


# ==========================================
# 3. MAIN EVALUATION LOOP
# ==========================================
def main():
    if not os.path.exists(PERTURBED_ROOT):
        print(f"Directory {PERTURBED_ROOT} does not exist!")
        return

    perturbations = [
        d for d in os.listdir(PERTURBED_ROOT)
        if os.path.isdir(os.path.join(PERTURBED_ROOT, d))
    ]

    print(f"Found {len(perturbations)} perturbation categories. Starting batch evaluation...\n")

    for pert_name in perturbations:
        pert_path = os.path.join(PERTURBED_ROOT, pert_name)

        intensities = [
            d for d in os.listdir(pert_path)
            if os.path.isdir(os.path.join(pert_path, d))
        ]

        for intensity in intensities:
            scan_dir = os.path.join(pert_path, intensity)
            scan_files = sorted(glob.glob(os.path.join(scan_dir, '*.npy')))

            if not scan_files:
                continue

            out_dir = os.path.join(OUTPUT_ROOT, pert_name, intensity)
            os.makedirs(out_dir, exist_ok=True)

            print(f"--- Evaluating: {pert_name} | {intensity} ({len(scan_files)} frames) ---")

            for npy_file in scan_files:
                frame_id = os.path.basename(npy_file).replace('.npy', '')
                json_path = os.path.join(out_dir, f"{frame_id}_detections.json")

                # Resume logic
                if os.path.exists(json_path):
                    continue

                points, z_shift = normalize_data(npy_file)

                frame_detections = detect_clusters(points)

                # Undo z-shift for visual/output consistency
                for det in frame_detections:
                    det['box'][2] -= z_shift

                save_detections_json(frame_detections, frame_id, json_path)

    print(f"\nEvaluation completely finished! All detections saved in {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()