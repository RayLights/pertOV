#!/usr/bin/env python3
import rospy
import numpy as np
import traceback
from sensor_msgs.msg import PointCloud2
from nav_msgs.msg import Odometry
#from ros_numpy_master.src.ros_numpy import registry as ros_numpy
import ros_numpy
import tf.transformations as tr
from jsk_recognition_msgs.msg import BoundingBoxArray
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning, module="scipy.stats")

from perturbationdrive import LidarPerturbation

class LidarPerturberNode:
    def __init__(self):
        rospy.init_node('lidar_perturbation_node')

        # ==========================================
        #           USER CONFIGURATION
        # ==========================================
        PERTURBATION_NAMES = [
            # --- (A) Weather & Environment ---
            "simulate_snow", "simulate_snow_sweep", "snow_sim", "fast_snow",
            "rain_sim", "fast_rain",
            "simulate_fog", "fog_sim", "fast_fog",
            "scene_glare_noise",

            # --- (B) Sensor & FOV Artifacts ---
            "density_dec_global", "pointsreducing",
            "reduce_LiDAR_beamsV2",
            "cutout_local",
            "lidar_crosstalk_noise", "lidar_inject_ghost_points",
            "fov_filter",

            # --- (C) Global Noise ---
            "gaussian_noise_lidar",
            "uniform_noise",
            "impulse_noise_lidar",

            # --- (D) Local Corruptions (BBox required) ---
            "density_dec_bbox",
            "cutout_bbox",
            "gaussian_noise_bbox",
            "uniform_noise_bbox",
            "impulse_noise_bbox",

            # --- (E) Affine Transformations (BBox required) ---
            "shear_bbox",
            "scale_bbox",
            "rotation_bbox",

            # --- (F) Motion & Alignment ---
            "pts_motion",
            "moving_noise_bbox", #(BBox required)
            "spatial_alignment_noise", "transform_points"
        ]
        
            
        self.perturbation_name = PERTURBATION_NAMES[0] 
        self.intensity = 2
        
        # Topics
        self.input_topic = "/velodyne_points" 
        self.output_topic = "/velodyne_points/perturbed"
        self.odom_topic = "/odom"  
        self.bbox_topic = "/detected_objects_bboxes"
        
        # Split Topics for Ground/No-Ground Stacking
        self.ground_topic = "/points_ground"
        self.no_ground_topic = "/points_no_ground"

        # State Variables
        self.latest_msg = None
        self.latest_odom = None
        self.latest_bboxes = None
        self.latest_ground = None
        self.latest_no_ground = None
        self.new_data_available = False
        # ==========================================

        rospy.loginfo(f"Initializing LiDAR Perturbation: {self.perturbation_name} at intensity {self.intensity}")

        self.perturber = LidarPerturbation(funcs=[self.perturbation_name])
        
        # Subscribers
        self.sub = rospy.Subscriber(self.input_topic, PointCloud2, self.lidar_callback)
        self.odom_sub = rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback)
        self.bbox_sub = rospy.Subscriber(self.bbox_topic, BoundingBoxArray, self.bbox_callback)
        self.ground_sub = rospy.Subscriber(self.ground_topic, PointCloud2, self.ground_callback)
        self.no_ground_sub = rospy.Subscriber(self.no_ground_topic, PointCloud2, self.no_ground_callback)
        
        # Publisher
        self.pub = rospy.Publisher(self.output_topic, PointCloud2, queue_size=1)
        rospy.loginfo("LiDAR Perturbation Node Ready.")

    def odom_callback(self, msg):
        self.latest_odom = msg

    def bbox_callback(self, msg):
        self.latest_bboxes = msg

    def ground_callback(self, msg):
        self.latest_ground = msg
        
    def no_ground_callback(self, msg):
        self.latest_no_ground = msg

    def lidar_callback(self, msg):
        self.latest_msg = msg
        self.new_data_available = True

    def convert_bboxes_to_numpy(self, bbox_array_msg):
        if not bbox_array_msg.boxes:
            return np.empty((0, 7))
            
        bboxes_np = np.zeros((len(bbox_array_msg.boxes), 7))
        
        for i, box in enumerate(bbox_array_msg.boxes):
            bboxes_np[i, 0] = box.pose.position.x
            bboxes_np[i, 1] = box.pose.position.y
            bboxes_np[i, 2] = 0.0 
            bboxes_np[i, 3] = box.dimensions.y  
            bboxes_np[i, 4] = box.dimensions.x  
            bboxes_np[i, 5] = 20.0 
            
            quat = [
                box.pose.orientation.x,
                box.pose.orientation.y,
                box.pose.orientation.z,
                box.pose.orientation.w
            ]
            _, _, yaw = tr.euler_from_quaternion(quat)
            bboxes_np[i, 6] = yaw 
            
        return bboxes_np
    
    def run(self):
        rate = rospy.Rate(10) 
        
        while not rospy.is_shutdown():
            if self.new_data_available and self.latest_msg is not None:
                msg = self.latest_msg
                self.new_data_available = False
                
                try:
                    # Default conversion for the full point cloud
                    pc_struct = ros_numpy.numpify(msg)  
                    
                    if pc_struct.size == 0:
                        continue 
                        
                    points_np = np.zeros((pc_struct.shape[0],5), dtype=np.float32)
                    points_np[:,0] = pc_struct['x']
                    points_np[:,1] = pc_struct['y'] 
                    points_np[:,2] = pc_struct['z']
                    points_np[:,3] = pc_struct['intensity']
                    points_np[:,4] = pc_struct['ring']

                    # =======================================================
                    #               PERTURBATION ROUTINES
                    # =======================================================
                    if self.perturbation_name in ["spatial_alignment_noise"]:
                        trans = [self.latest_odom.pose.pose.position.x, self.latest_odom.pose.pose.position.y, self.latest_odom.pose.pose.position.z]
                        rot = [self.latest_odom.pose.pose.orientation.x, self.latest_odom.pose.pose.orientation.y, self.latest_odom.pose.pose.orientation.z, self.latest_odom.pose.pose.orientation.w]
                        
                        ori_pose = tr.quaternion_matrix(rot)
                        ori_pose[0:3, 3] = trans
                        
                        if self.perturbation_name == "spatial_alignment_noise":
                            noisy_pose = self.perturber.perturbation(ori_pose, self.perturbation_name, self.intensity)
                            error_matrix = np.dot(np.linalg.inv(ori_pose), noisy_pose)
                            xyz1 = np.ones((points_np.shape[0], 4))
                            xyz1[:, :3] = points_np[:, :3]
                            transformed_xyz = np.dot(xyz1, error_matrix.T)
                            perturbed_points = points_np.copy()
                            perturbed_points[:, :3] = transformed_xyz[:, :3]
                            

                    elif self.perturbation_name.endswith("_bbox"):
                        if self.latest_bboxes is None:
                            rospy.logwarn_throttle(2, "Waiting for bounding boxes on /detected_objects_bboxes...")
                            continue
                            
                        bbox_np = self.convert_bboxes_to_numpy(self.latest_bboxes)
                        
                        if bbox_np.shape[0] > 0:
                            perturbed_points = self.perturber.perturbation(
                                points_np, 
                                self.perturbation_name, 
                                self.intensity,
                                bbox=bbox_np 
                            )
                        else:
                            perturbed_points = points_np.copy()

                    elif self.perturbation_name == "simulate_snow":
                        if self.latest_ground is None or self.latest_no_ground is None:
                            rospy.logwarn_throttle(2, "Waiting for ground/no_ground topics...")
                            continue
                            
                        ground_struct = ros_numpy.numpify(self.latest_ground)
                        no_ground_struct = ros_numpy.numpify(self.latest_no_ground)
                        
                        if ground_struct.size == 0 or no_ground_struct.size == 0:
                            continue

                        # Helper to extract fields
                        def extract_5d(struct_arr):
                            arr = np.zeros((struct_arr.shape[0], 5), dtype=np.float32)
                            arr[:, 0] = struct_arr['x']
                            arr[:, 1] = struct_arr['y']
                            arr[:, 2] = struct_arr['z']
                            arr[:, 3] = struct_arr['intensity']
                            if 'ring' in struct_arr.dtype.names:
                                arr[:, 4] = struct_arr['ring']
                            return arr

                        ground_np = extract_5d(ground_struct)
                        no_ground_np = extract_5d(no_ground_struct)
                        
                        # Stack them: Ground first, then obstacles
                        points_np = np.vstack((ground_np, no_ground_np))

                        # Raw ID 24 is 'flat.driveable_surface'
                        # The learning_map translates 24 -> 11.
                        # We use 24 here so the library's internal mapper handles it correctly.
                        labels = np.zeros(points_np.shape[0], dtype=np.int32)
                        labels[:ground_np.shape[0]] = 24 

                        try:
                            perturbed_points = self.perturber.perturbation(
                                points_np, 
                                self.perturbation_name, 
                                self.intensity,
                                beam_divergence=0.17,
                                label=labels
                            )
                        except Exception as e:
                            rospy.logerr(f"Snow simulation failed: {e}")
                            perturbed_points = points_np.copy()
                    else:
                        perturbed_points = self.perturber.perturbation(
                            points_np, 
                            self.perturbation_name, 
                            self.intensity
                        )
                        
                    if isinstance(perturbed_points, tuple):
                        perturbed_points = perturbed_points[0]

                    # =======================================================
                    #               FIELD RECONSTRUCTION
                    # =======================================================
                    num_cols = perturbed_points.shape[1]
                    
                    if num_cols == 5:
                        point_dtype = [('x', np.float32), ('y', np.float32), ('z', np.float32), ('intensity', np.float32), ('ring', np.float32)]
                    else:
                        point_dtype = [('x', np.float32), ('y', np.float32), ('z', np.float32), ('intensity', np.float32)]

                    structured_points = np.zeros(perturbed_points.shape[0], dtype=point_dtype)
                    
                    structured_points['x'] = perturbed_points[:, 0]
                    structured_points['y'] = perturbed_points[:, 1]
                    structured_points['z'] = perturbed_points[:, 2]
                    structured_points['intensity'] = perturbed_points[:, 3]
                    if num_cols == 5:
                        structured_points['ring'] = perturbed_points[:, 4]

                    # Fast Conversion and Publish
                    out_msg = ros_numpy.msgify(PointCloud2, structured_points)
                    
                    out_msg.header.frame_id = msg.header.frame_id

                    
                    out_msg.header.stamp = msg.header.stamp

                    self.pub.publish(out_msg)

                except Exception as e:
                    rospy.logerr(f"Error processing point cloud: {traceback.format_exc()}")

            rate.sleep()

if __name__ == '__main__':
    try:
        node = LidarPerturberNode()
        node.run()
    except rospy.ROSInterruptException:
        pass