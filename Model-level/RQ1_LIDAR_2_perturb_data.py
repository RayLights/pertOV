#!/usr/bin/env python3
import os
import json
import numpy as np
import concurrent.futures
from pathlib import Path
from scipy.spatial.transform import Rotation as R
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning, module="scipy.stats")
from perturbationdrive import LidarPerturbation

# ==========================================
#            USER CONFIGURATION
# ==========================================
VELODYNE_DIR = "data/30th_extracted_frames/velodyne_points"
GROUND_DIR = "data/30th_extracted_frames/points_ground"
NO_GROUND_DIR = "data/30th_extracted_frames/points_no_ground"
ODOM_DIR = "data/30th_extracted_frames/odom"
BBOX_DIR = "data/30th_extracted_frames/bboxes"

OUTPUT_ROOT = "replication/Model-level/generated_data/LIDAR_perturbed_data"
MAX_WORKERS = 4

# Split the perturbations. DANGEROUS ones use heavy C++ physics and must be run sequentially.
DANGEROUS_PERTS = ["rain_sim", "snow_sim", "fog_sim"]

PERTURBATION_NAMES = [
    "shear_bbox",
    "lidar_inject_ghost_points", "pts_motion", "transform_points", "reduce_LiDAR_beamsV2",
    "pointsreducing", "simulate_fog", "rain_sim", "snow_sim", "fog_sim", "simulate_snow", "simulate_snow_sweep",
    "scene_glare_noise", "lidar_crosstalk_noise", "density_dec_global", "cutout_local",
    "gaussian_noise_lidar", "uniform_noise", "impulse_noise_lidar", "fov_filter", "fast_rain", "fast_fog",
    "fast_snow", "moving_noise_bbox", "density_dec_bbox", "cutout_bbox", "gaussian_noise_bbox",
    "uniform_noise_bbox", "impulse_noise_bbox", "shear_bbox", "scale_bbox", "rotation_bbox"
]
LIMITED_INTENSITY_ALGOS = [
    "pts_motion", "transform_points", "reduce_LiDAR_beamsV2", "pointsreducing",
    "simulate_fog", "simulate_snow", "simulate_snow_sweep"
]

PERTURBATION_NAMES = ["simulate_snow"]
# ==========================================
#            DATA LOADING HELPERS
# ==========================================
def load_odom(file_path):
    if not os.path.exists(file_path):
        return None
    with open(file_path, 'r') as f:
        data = json.load(f)
    pos, ori = data['position'], data['orientation']
    matrix = np.eye(4)
    matrix[:3, :3] = R.from_quat([ori['x'], ori['y'], ori['z'], ori['w']]).as_matrix()
    matrix[:3, 3] = [pos['x'], pos['y'], pos['z']]
    return matrix

def load_bboxes(file_path):
    if not os.path.exists(file_path):
        return np.empty((0, 7))
    with open(file_path, 'r') as f:
        data = json.load(f)
    boxes = data.get('boxes', [])
    if not boxes:
        return np.empty((0, 7))
    bboxes_np = np.zeros((len(boxes), 7))
    for i, box in enumerate(boxes):
        bboxes_np[i, 0:3] = [box['position']['x'], box['position']['y'], box['position']['z']]
        bboxes_np[i, 3:6] = [box['dimensions']['x'], box['dimensions']['y'], box['dimensions']['z']]
        bboxes_np[i, 6] = 0.0
    return bboxes_np

# ==========================================
#            WORKER FUNCTION
# ==========================================
def generate_single_frame(pert_name, intensity, frame_filename, data, save_path):
    output_file = save_path / frame_filename
    if output_file.exists():
        return True

    frame_id = data['frame_id']

    try:
        perturber = LidarPerturbation(funcs=[pert_name])

        # IMPORTANT:
        # Use ONLY the no-ground points as input for perturbation.
        #points_np = data['points_no_ground'].copy()

        # SPECIAL CASE: simulate_snow
        # Also run it only on the no-ground cloud.
        if pert_name == "simulate_snow":
            ground_path = os.path.join(GROUND_DIR, frame_filename)
            no_ground_path = os.path.join(NO_GROUND_DIR, frame_filename)
            
            if not os.path.exists(ground_path) or not os.path.exists(no_ground_path):
                return False

            ground_pts = np.load(ground_path)
            no_ground_pts = np.load(no_ground_path)
            
            # Combine and label
            points_np = np.vstack((ground_pts, no_ground_pts))
            labels = np.zeros(points_np.shape[0], dtype=np.int32)
            labels[:ground_pts.shape[0]] = 24  # Ground label

            perturbed_points = perturber.perturbation(
                points_np, pert_name, intensity,
                beam_divergence=0.17, label=labels
            )

        # STANDARD CASES
        else:
            if pert_name in ["spatial_alignment_noise", "fulltrajectory_noise"]:
                ori_pose = data['odom']
                if ori_pose is None:
                    return False

                if pert_name == "spatial_alignment_noise":
                    noisy_pose = perturber.perturbation(ori_pose, pert_name, intensity)
                    error_matrix = np.dot(np.linalg.inv(ori_pose), noisy_pose)
                    xyz1 = np.ones((points_np.shape[0], 4))
                    xyz1[:, :3] = points_np[:, :3]
                    points_np[:, :3] = np.dot(xyz1, error_matrix.T)[:, :3]
                    perturbed_points = points_np
                else:
                    perturbed_points = perturber.perturbation(
                        points_np, pert_name, intensity, pc_pose=ori_pose
                    )

            elif pert_name.endswith("_bbox"):
                perturbed_points = perturber.perturbation(
                    points_np, pert_name, intensity, bbox=data['bbox']
                )
            else:
                perturbed_points = perturber.perturbation(points_np, pert_name, intensity)

        if isinstance(perturbed_points, tuple):
            perturbed_points = perturbed_points[0]

        np.save(output_file, perturbed_points.astype(np.float32))
        return True

    except Exception as e:
        print(f"  [!] Error on {frame_id} with {pert_name}: {e}")
        return False

# ==========================================
#            MAIN EVALUATION LOOP
# ==========================================
def run_generation():
    # Use the no-ground directory as the primary source of frames
    frame_files = sorted([f for f in os.listdir(NO_GROUND_DIR) if f.endswith('.npy')])
    if not frame_files:
        print("No no-ground point clouds found!")
        return

    print(f"📥 Loading {len(frame_files)} no-ground frames, bounding boxes, and odometry into RAM...")
    ram_cache = {}
    for f in frame_files:
        frame_id = os.path.splitext(f)[0]

        points_no_ground = np.load(os.path.join(NO_GROUND_DIR, f))
        odom = load_odom(os.path.join(ODOM_DIR, f"{frame_id}.json"))
        bbox = load_bboxes(os.path.join(BBOX_DIR, f"{frame_id}.json"))

        ram_cache[f] = {
            'frame_id': frame_id,
            'points_no_ground': points_no_ground,
            'odom': odom,
            'bbox': bbox
        }

    print("⚡ RAM Cache ready. Starting generation...\n")

    for pert_name in PERTURBATION_NAMES:
        valid_intensities = [0, 1, 2] if pert_name in LIMITED_INTENSITY_ALGOS else [0, 1, 2, 3, 4]

        # -------------------------------------------------------------
        # BRANCH 1: THE DANGEROUS C++ ALGORITHMS (Run Sequentially)
        # -------------------------------------------------------------
        if pert_name in DANGEROUS_PERTS:
            for intensity in valid_intensities:
                save_path = Path(OUTPUT_ROOT) / pert_name / f"intensity_{intensity}"
                save_path.mkdir(parents=True, exist_ok=True)
                print(f"--- Generating (Sequential): {pert_name} | Intensity {intensity} ---")

                for frame_filename in frame_files:
                    generate_single_frame(
                        pert_name, intensity, frame_filename,
                        ram_cache[frame_filename], save_path
                    )

        # -------------------------------------------------------------
        # BRANCH 2: THE SAFE ALGORITHMS (Run in Parallel)
        # -------------------------------------------------------------
        else:
            for intensity in valid_intensities:
                save_path = Path(OUTPUT_ROOT) / pert_name / f"intensity_{intensity}"
                save_path.mkdir(parents=True, exist_ok=True)
                print(f"--- Generating (Parallel): {pert_name} | Intensity {intensity} ---")

                with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
                    futures = []
                    for frame_filename in frame_files:
                        futures.append(
                            executor.submit(
                                generate_single_frame, pert_name, intensity,
                                frame_filename, ram_cache[frame_filename], save_path
                            )
                        )

                    concurrent.futures.wait(futures)

    print(f"\n✅ Offline generation 100% complete! Data saved in: {OUTPUT_ROOT}")

if __name__ == '__main__':
    run_generation()