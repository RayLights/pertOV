#!/usr/bin/env python3
import rospy
import numpy as np
import traceback
import time
import csv
import os
import warnings
import sys
from sensor_msgs.msg import PointCloud2
from nav_msgs.msg import Odometry

# Flexible import for ros_numpy
#from ros_numpy_master.src.ros_numpy import registry as ros_numpy
import ros_numpy
import tf.transformations as tr
from jsk_recognition_msgs.msg import BoundingBoxArray

# Ignore the scipy runtime warnings (common in RANSAC weather sims)
warnings.filterwarnings("ignore", category=RuntimeWarning)
OUTPUT_CSV = "replication/rq2-HiL/generated_data/lidar_benchmarks_actual_machine.csv"
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
from perturbationdrive import LidarPerturbation

class LidarPerturberNode:
    def __init__(self):
        rospy.init_node('lidar_benchmark_node')

        # ==========================================
        #           USER CONFIGURATION
        # ==========================================
        self.PERTURBATION_NAMES = [
            "lidar_inject_ghost_points", "pts_motion", "transform_points", "reduce_LiDAR_beamsV2",        
            "pointsreducing", "simulate_snow", "simulate_fog",
            "rain_sim", "snow_sim", "fog_sim", "scene_glare_noise", "lidar_crosstalk_noise",       
            "density_dec_global", "cutout_local", "gaussian_noise_lidar", "uniform_noise",               
            "impulse_noise_lidar", "fov_filter",
            "fast_rain", "fast_fog", "fast_snow", "moving_noise_bbox", "density_dec_bbox",            
            "cutout_bbox", "gaussian_noise_bbox", "uniform_noise_bbox", "impulse_noise_bbox",          
            "shear_bbox", "scale_bbox", "rotation_bbox", "simulate_snow_sweep"               
        ]
        
        # Topic Names
        self.input_topic = "/velodyne_points" 
        self.output_topic = "/velodyne_points/perturbed"
        self.odom_topic = "/odom"
        self.bbox_topic = "/detected_objects_bboxes"
        self.ground_topic = "/points_ground"
        self.no_ground_topic = "/points_no_ground"
        
        # State
        self.latest_bboxes = None
        self.latest_msg = None
        self.latest_odom = None
        self.latest_ground = None
        self.latest_no_ground = None
        self.new_data_available = False

        # ==========================================
        #      RESUME LOGIC & CSV SETUP
        # ==========================================
        self.csv_filename = OUTPUT_CSV
        self.completed_tasks = set()

        if os.path.exists(self.csv_filename):
            with open(self.csv_filename, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    self.completed_tasks.add((row['algorithm'], int(row['intensity'])))
            rospy.loginfo(f"Resuming: Skipping {len(self.completed_tasks)} completed benchmarks.")

        self.csv_file = open(self.csv_filename, 'a', newline='')
        self.csv_writer = csv.writer(self.csv_file)
        
        if os.stat(self.csv_filename).st_size == 0:
            self.csv_writer.writerow([
                'algorithm', 'intensity', 'frames_processed', 
                'avg_pert_time_ms', 'max_pert_time_ms', 
                'avg_total_time_ms', 'max_total_time_ms'
            ])
            
        rospy.on_shutdown(self.shutdown_hook)

        # Subscribers
        self.sub = rospy.Subscriber(self.input_topic, PointCloud2, self.lidar_callback)
        self.odom_sub = rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback)
        self.bbox_sub = rospy.Subscriber(self.bbox_topic, BoundingBoxArray, self.bbox_callback)
        self.ground_sub = rospy.Subscriber(self.ground_topic, PointCloud2, self.ground_callback)
        self.no_ground_sub = rospy.Subscriber(self.no_ground_topic, PointCloud2, self.no_ground_callback)
        
        self.pub = rospy.Publisher(self.output_topic, PointCloud2, queue_size=1)
        
        rospy.loginfo("LiDAR Benchmark Node Initialized.")
        
        # Run Smoke Test
        self.smoke_test()

    def smoke_test(self):
        """Checks if all perturbations can be initialized without crashing."""
        rospy.loginfo("--- STARTING SMOKE TEST ---")
        failed = []
        for name in self.PERTURBATION_NAMES:
            try:
                _ = LidarPerturbation(funcs=[name])
                rospy.loginfo(f"[PASS] {name}")
            except Exception as e:
                rospy.logerr(f"[FAIL] {name}: {e}")
                failed.append(name)
        
        if failed:
            rospy.logerr(f"Smoke test failed for {len(failed)} algorithms: {failed}")
            rospy.logerr("Fix these before leaving or the benchmark will skip them.")
            # Give user 5 seconds to read before continuing
            time.sleep(5)
        else:
            rospy.loginfo("--- SMOKE TEST PASSED: ALL PERTURBATIONS READY ---")

    def shutdown_hook(self):
        if hasattr(self, 'csv_file') and not self.csv_file.closed:
            self.csv_file.close()

    def odom_callback(self, msg): self.latest_odom = msg
    def bbox_callback(self, msg): self.latest_bboxes = msg
    def ground_callback(self, msg): self.latest_ground = msg
    def no_ground_callback(self, msg): self.latest_no_ground = msg
    def lidar_callback(self, msg):
        self.latest_msg = msg
        self.new_data_available = True

    def extract_5d_strict(self, struct_arr):
        arr = np.zeros((struct_arr.shape[0], 5), dtype=np.float32)
        arr[:, 0], arr[:, 1], arr[:, 2] = struct_arr['x'], struct_arr['y'], struct_arr['z']
        arr[:, 3], arr[:, 4] = struct_arr['intensity'], struct_arr['ring']
        return arr

    def convert_bboxes_to_numpy(self, bbox_array_msg):
        if not bbox_array_msg.boxes: return np.empty((0, 7))
        bboxes_np = np.zeros((len(bbox_array_msg.boxes), 7))
        for i, box in enumerate(bbox_array_msg.boxes):
            bboxes_np[i, 0:2] = [box.pose.position.x, box.pose.position.y]
            bboxes_np[i, 3:5] = [box.dimensions.y, box.dimensions.x]
            bboxes_np[i, 5] = 2.0 
            quat = [box.pose.orientation.x, box.pose.orientation.y, box.pose.orientation.z, box.pose.orientation.w]
            _, _, yaw = tr.euler_from_quaternion(quat)
            bboxes_np[i, 6] = yaw 
        return bboxes_np
    
    def run(self):
        for pert_name in self.PERTURBATION_NAMES:
            limited_intensity_algos = ["pts_motion", "transform_points", "reduce_LiDAR_beamsV2", "pointsreducing", "simulate_snow_sweep", "simulate_snow", "simulate_fog"]
            valid_intensities = [0, 1, 2] if pert_name in limited_intensity_algos else [0, 1, 2, 3, 4]

            for intensity in valid_intensities:
                if (pert_name, intensity) in self.completed_tasks:
                    continue
                
                try:
                    self.perturber = LidarPerturbation(funcs=[pert_name])
                except:
                    continue # Already caught in smoke test, skip during run
                    
                rospy.loginfo(f"BENCHMARKING: {pert_name} (Int: {intensity})")
                
                frame_pert_times_ms = []
                frame_total_times_ms = []
                benchmark_start_time = time.time()
                
                while (time.time() - benchmark_start_time < 10.0) and not rospy.is_shutdown():
                    if self.new_data_available and self.latest_msg is not None:
                        msg = self.latest_msg
                        self.new_data_available = False
                        total_start_time = time.perf_counter()
                        
                        try:
                            # --- PREP DATA ---
                            if pert_name == "simulate_snow":
                                if self.latest_ground is None or self.latest_no_ground is None:
                                    continue
                                ground_np = self.extract_5d_strict(ros_numpy.numpify(self.latest_ground))
                                no_ground_np = self.extract_5d_strict(ros_numpy.numpify(self.latest_no_ground))
                                points_np = np.vstack((ground_np, no_ground_np))
                                labels = np.zeros(points_np.shape[0], dtype=np.int32)
                                labels[:ground_np.shape[0]] = 24 
                            else:
                                pc_struct = ros_numpy.numpify(msg)
                                if pc_struct.size == 0: continue
                                points_np = self.extract_5d_strict(pc_struct)

                            pert_start_time = time.perf_counter()

                            # --- EXECUTE ---
                            if pert_name in ["spatial_alignment_noise", "fulltrajectory_noise"]:
                                # 1. Extract Position and Orientation from Odometry
                                trans = [
                                    self.latest_odom.pose.pose.position.x, 
                                    self.latest_odom.pose.pose.position.y, 
                                    self.latest_odom.pose.pose.position.z
                                ]
                                rot = [
                                    self.latest_odom.pose.pose.orientation.x, 
                                    self.latest_odom.pose.pose.orientation.y, 
                                    self.latest_odom.pose.pose.orientation.z, 
                                    self.latest_odom.pose.pose.orientation.w
                                ]

                                # 2. Build the 4x4 Homogeneous Transformation Matrix
                                ori_pose = tr.quaternion_matrix(rot)
                                ori_pose[0:3, 3] = trans

                                

                                # 3. Handle Static Calibration Error (Spatial Alignment)
                                if pert_name == "spatial_alignment_noise":
                                    # Perturb the pose and find the delta (error matrix)
                                    noisy_pose = self.perturber.perturbation(ori_pose, pert_name, intensity)
                                    error_matrix = np.dot(np.linalg.inv(ori_pose), noisy_pose)
                                    
                                    # Convert points to homogeneous coordinates (x, y, z, 1)
                                    xyz1 = np.ones((points_np.shape[0], 4))
                                    xyz1[:, :3] = points_np[:, :3]
                                    
                                    # Apply transformation and extract perturbed XYZ
                                    transformed_xyz = np.dot(xyz1, error_matrix.T)
                                    perturbed_points = points_np.copy()
                                    perturbed_points[:, :3] = transformed_xyz[:, :3]

                                # 4. Handle Dynamic Motion Distortion (Full Trajectory)
                                elif pert_name == "fulltrajectory_noise":
                                    perturbed_points = self.perturber.perturbation(
                                        points_np, 
                                        pert_name, 
                                        intensity,
                                        pc_pose=ori_pose
                                    )
                            elif pert_name.endswith("_bbox"):
                                if self.latest_bboxes is None: continue
                                bbox_np = self.convert_bboxes_to_numpy(self.latest_bboxes)
                                perturbed_points = self.perturber.perturbation(points_np, pert_name, intensity, bbox=bbox_np)
                            
                            elif pert_name == "simulate_snow":
                                # Re-using labels and divergence from your stable logic
                                perturbed_points = self.perturber.perturbation(points_np, pert_name, intensity, beam_divergence=0.17, label=labels)
                            
                            else:
                                perturbed_points = self.perturber.perturbation(points_np, pert_name, intensity)
                                
                            if isinstance(perturbed_points, tuple): perturbed_points = perturbed_points[0]

                            pert_time_ms = (time.perf_counter() - pert_start_time) * 1000
                            frame_pert_times_ms.append(pert_time_ms)

                            # --- RECONSTRUCT & PUB ---
                            point_dtype = [('x', np.float32), ('y', np.float32), ('z', np.float32), ('intensity', np.float32), ('ring', np.float32)]
                            structured_points = np.zeros(perturbed_points.shape[0], dtype=point_dtype)
                            structured_points['x'], structured_points['y'], structured_points['z'] = perturbed_points[:, 0], perturbed_points[:, 1], perturbed_points[:, 2]
                            structured_points['intensity'], structured_points['ring'] = perturbed_points[:, 3], perturbed_points[:, 4]

                            out_msg = ros_numpy.msgify(PointCloud2, structured_points)
                            out_msg.header.frame_id = msg.header.frame_id
                            out_msg.header.stamp = rospy.Time.now()
                            self.pub.publish(out_msg)
                            
                            total_time_ms = (time.perf_counter() - total_start_time) * 1000
                            frame_total_times_ms.append(total_time_ms)

                        except Exception:
                            rospy.logerr(traceback.format_exc())

                    rospy.sleep(0.001)
                
                # --- LOGGING ---
                if frame_total_times_ms:
                    avg_pert, max_pert = np.mean(frame_pert_times_ms), np.max(frame_pert_times_ms)
                    avg_tot, max_tot = np.mean(frame_total_times_ms), np.max(frame_total_times_ms)
                    self.csv_writer.writerow([pert_name, intensity, len(frame_total_times_ms), avg_pert, max_pert, avg_tot, max_tot])
                    self.csv_file.flush()
                else:
                    rospy.logwarn(f"No data captured for {pert_name}")

        rospy.loginfo("BENCHMARK COMPLETE.")
        rospy.signal_shutdown("Finished.")

if __name__ == '__main__':
    try:
        LidarPerturberNode().run()
    except rospy.ROSInterruptException:
        pass