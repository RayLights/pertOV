#!/usr/bin/env python3
import rospy
import cv2
import numpy as np

from cv_bridge import CvBridge
from sensor_msgs.msg import Image
import traceback

#from perturbationdrive.perturbationdrive import ImagePerturbation 
from perturbationdrive import ImagePerturbation

class CameraPerturber:  
    def __init__(self):
        rospy.init_node('perturbation_node')
        self.bridge = CvBridge()
        
        # ==========================================
        #           USER CONFIGURATION
        # ==========================================
        
        # Select one of 50 perturbations here.
        PERTURBATION_NAMES = [
            # --- (A) Noise Perturbations ---
            "gaussian_noise", 
            "impulse_noise", 
            "jpeg_filter", 
            "speckle_noise_filter",
    
            # --- (B) Blur and Focus Perturbations ---
            "defocus_blur", 
            "motion_blur", 
            "gaussian_blur", 
            "low_pass_filter",
            
            # --- (C) Weather Perturbations ---
            "glass_blur", 
            "frost_filter", 
            "snow_filter", 
            "fog_filter", 
            "increase_brightness", 
            "decrease_brightness", 
            "contrast",
            "static_rain_filter", 
            "static_lightning_filter", 
            "static_smoke_filter", 
            "static_sun_filter",
            "static_snow_filter",
            #dynamic ones below
            "dynamic_snow_filter", 
            "dynamic_rain_filter", 
            "dynamic_raindrop_filter", 
            "dynamic_sun_filter", 
            "dynamic_lightning_filter", 
            "dynamic_smoke_filter",
            
            # --- (D) Distortion Perturbations ---
            "elastic", 
            "pixelate", 
            "sample_pairing_filter", 
            "sharpen_filter", 
            "high_pass_filter",
            
            # --- (E) Affine Transformations ---
            "shear_image", 
            "scale_image", 
            "translate_image", 
            "rotate_image", 
            "reflection_filter",
            
            # --- (F) Graphic Patterns ---
            "splatter_mapping", 
            "dotted_lines_mapping", 
            "zigzag_mapping", 
            "canny_edges_mapping",
            "object_overlay", 
            "static_object_overlay", 
            "dynamic_object_overlay",
            
            # --- (G) Color and Tone Adjustments ---
            "false_color_filter", 
            "histogram_equalisation", 
            "white_balance_filter", 
            "grayscale_filter", 
            "saturation_filter", 
            "saturation_decrease_filter", 
            "posterize_filter",
            ]
        
            
        self.perturbation_name = PERTURBATION_NAMES[0] # Default to first element
        
        # Set intensity (usually 0 to 4)
        self.intensity = 2
        
        # Set your camera resolution (Height, Width)
        # It is CRITICAL this matches your input topic image size for dynamic masks to work.
        self.image_shape = (503, 800) 
        
        # Topic Names
        self.input_topic = "/gmsl_camera/front_narrow/image_raw" 
        self.output_topic = "/gmsl_camera/front_narrow/perturbed"
        
        # ==========================================
        
        rospy.loginfo(f"Initializing Perturbation: {self.perturbation_name} at intensity {self.intensity}")
        
        # Initialize the Controller
        # We pass the chosen function in a list so it only loads necessary assets
        self.perturber = ImagePerturbation(
            funcs=[self.perturbation_name], 
            image_size=self.image_shape
        )
        
        self.sub = rospy.Subscriber(self.input_topic, Image, self.image_callback)
        self.pub = rospy.Publisher(self.output_topic, Image, queue_size=1)
        rospy.loginfo("Perturbation Node Ready.")

    def image_callback(self, msg):
        try:
            # 1. Convert Input
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            
            # 2. Fix Float -> Int & Color (if necessary)
            if cv_image.dtype == np.float32:
                cv_image = (cv_image * 255).astype(np.uint8)
            
            # Handle RGB/BGR mismatch common in ROS
            if msg.encoding == "rgb8" or msg.encoding == "32FC3":
                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_RGB2BGR)

            # 3. Apply Perturbation
            # The class handles the logic for static vs dynamic internally
            perturbed_img = self.perturber.perturbation(
                cv_image, 
                self.perturbation_name, 
                self.intensity
            )
            
            # 4. Publish
            # Ensure uint8 output
            perturbed_img = perturbed_img.astype(np.uint8)
            
            out_msg = self.bridge.cv2_to_imgmsg(perturbed_img, encoding="bgr8")
            out_msg.header = msg.header
            self.pub.publish(out_msg)

        except Exception as e:
            rospy.logerr(traceback.format_exc())

if __name__ == '__main__':
    try:
        CameraPerturber()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass