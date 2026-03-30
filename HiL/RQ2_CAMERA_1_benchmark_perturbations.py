#!/usr/bin/env python3
import rospy
import cv2
import numpy as np
import time
import csv
import os
import traceback
import warnings
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

# Flexible import for your specific perturbation drive
from perturbationdrive.perturbationdrive import ImagePerturbation 

# Ignore standard image-processing warnings
warnings.filterwarnings("ignore")
OUTPUT_CSV = "replication/rq2-HiL/generated_data/image_benchmarks_actual_machine.csv"
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
class ImageBenchmarkNode:
    def __init__(self):
        rospy.init_node('image_benchmark_node')
        self.bridge = CvBridge()
        
        # ==========================================
        #           USER CONFIGURATION
        # ==========================================
        self.PERTURBATION_NAMES = [
            "gaussian_noise", "poisson_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", 
            "zoom_blur", "increase_brightness", "contrast", "elastic", "pixelate", "jpeg_filter", "shear_image", 
            "translate_image", "scale_image", "rotate_image", "fog_mapping", "splatter_mapping",
            "dotted_lines_mapping", "zigzag_mapping", "canny_edges_mapping", "speckle_noise_filter",
            "false_color_filter", "high_pass_filter", "low_pass_filter", "phase_scrambling",
            "histogram_equalisation", "reflection_filter", "white_balance_filter", "sharpen_filter",
            "grayscale_filter", "posterize_filter", "cutout_filter", "sample_pairing_filter", "gaussian_blur",
            "saturation_filter", "saturation_decrease_filter", "fog_filter", "frost_filter", "snow_filter",
            "object_overlay",
            
            "static_lightning_filter", "static_smoke_filter", "static_sun_filter", "static_rain_filter",
            "static_snow_filter","static_object_overlay",
            
            "dynamic_snow_filter", "dynamic_rain_filter", "dynamic_raindrop_filter", 
            "dynamic_object_overlay", "dynamic_sun_filter", "dynamic_lightning_filter", "dynamic_smoke_filter"
        ]
        
        # Topic Names
        self.input_topic = "/gmsl_camera/front_narrow/image_raw" 
        self.output_topic = "/gmsl_camera/front_narrow/perturbed"
        
        # Critical for dynamic masks (Height, Width)
        self.image_shape = (503, 800) 
        
        self.latest_msg = None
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
        
        # Sub/Pub
        self.sub = rospy.Subscriber(self.input_topic, Image, self.image_callback, queue_size=1)
        self.pub = rospy.Publisher(self.output_topic, Image, queue_size=1)
        
        rospy.loginfo("Image Benchmark Node Ready. Initializing Smoke Test...")
        self.smoke_test()

    def smoke_test(self):
        """Checks if all perturbations load assets correctly before leaving the lab."""
        rospy.loginfo("--- STARTING IMAGE SMOKE TEST ---")
        failed = []
        for name in self.PERTURBATION_NAMES:
            try:
                # Instantiate to check if files exist
                _ = ImagePerturbation(funcs=[name], image_size=self.image_shape)
                rospy.loginfo(f"[PASS] {name}")
            except Exception as e:
                rospy.logerr(f"[FAIL] {name}: {e}")
                failed.append(name)
        
        if failed:
            rospy.logerr(f"Smoke test failed for: {failed}. Press Ctrl+C now if you need to fix paths.")
            time.sleep(5)
        else:
            rospy.loginfo("--- ALL IMAGE PERTURBATIONS READY ---")

    def shutdown_hook(self):
        if hasattr(self, 'csv_file') and not self.csv_file.closed:
            self.csv_file.close()

    def image_callback(self, msg):
        self.latest_msg = msg
        self.new_data_available = True

    def run(self):
        for pert_name in self.PERTURBATION_NAMES:
            
            # --- INITIALIZE & DYNAMIC LOADING DELAY ---
            try:
                self.perturber = ImagePerturbation(funcs=[pert_name], image_size=self.image_shape)
            except:
                continue

            if "dynamic" in pert_name.lower():
                rospy.loginfo(f"[{pert_name}] is dynamic. Sleeping 120s for mask loading...")
                rospy.sleep(120.0)

            for intensity in range(5): # 0, 1, 2, 3, 4
                if (pert_name, intensity) in self.completed_tasks:
                    continue
                    
                rospy.loginfo(f"RUNNING: {pert_name} | Intensity: {intensity}")
                
                frame_pert_times_ms = []
                frame_total_times_ms = []
                benchmark_start_time = time.time()
                
                # Benchmark for 10 seconds per intensity level
                while (time.time() - benchmark_start_time < 10.0) and not rospy.is_shutdown():
                    if self.new_data_available and self.latest_msg is not None:
                        msg = self.latest_msg
                        self.new_data_available = False
                        total_start_time = time.perf_counter()
                        
                        try:
                            # 1. Image Conversion
                            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
                            if cv_image.dtype == np.float32:
                                cv_image = (cv_image * 255).astype(np.uint8)
                            if msg.encoding in ["rgb8", "32FC3"]:
                                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_RGB2BGR)

                            # 2. Perturbation Apply
                            pert_start_time = time.perf_counter()
                            perturbed_img = self.perturber.perturbation(cv_image, pert_name, intensity)
                            pert_time_ms = (time.perf_counter() - pert_start_time) * 1000
                            frame_pert_times_ms.append(pert_time_ms)

                            # 3. Final Publish
                            perturbed_img = perturbed_img.astype(np.uint8)
                            out_msg = self.bridge.cv2_to_imgmsg(perturbed_img, encoding="bgr8")
                            out_msg.header = msg.header
                            self.pub.publish(out_msg)
                            
                            total_time_ms = (time.perf_counter() - total_start_time) * 1000
                            frame_total_times_ms.append(total_time_ms)

                        except Exception:
                            rospy.logerr(traceback.format_exc())

                    rospy.sleep(0.001)
                
                # --- LOGGING TO CSV ---
                if frame_total_times_ms:
                    avg_pert, max_pert = np.mean(frame_pert_times_ms), np.max(frame_pert_times_ms)
                    avg_tot, max_tot = np.mean(frame_total_times_ms), np.max(frame_total_times_ms)
                    self.csv_writer.writerow([pert_name, intensity, len(frame_total_times_ms), avg_pert, max_pert, avg_tot, max_tot])
                    self.csv_file.flush()
                else:
                    rospy.logwarn(f"No frames processed for {pert_name} at intensity {intensity}")

        rospy.loginfo("--- ALL BENCHMARKS COMPLETED ---")
        rospy.signal_shutdown("Done.")

if __name__ == '__main__':
    try:
        node = ImageBenchmarkNode()
        node.run()
    except rospy.ROSInterruptException:
        pass