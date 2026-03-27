#!/usr/bin/env python3
import os
import cv2
import rosbag
from cv_bridge import CvBridge

# ==========================================
#           USER CONFIGURATION
# ==========================================
BAG_FILE = "../data/2025-11-07-17-17-52-003.bag"                        # Path to your .bag file
IMAGE_TOPIC = "/gmsl_camera/front_narrow/image_raw" # Your camera topic
OUTPUT_DIR = "../data/30th_extracted_frames/"            # Where to save the images

# IMPORTANT: If your bag is 5 minutes long at 30fps, that's 9,000 images.
# Running 275 perturbations on 9,000 images will take days.
# Set this to save only 1 out of every N frames (e.g., 30 = 1 frame per second)
SAVE_EVERY_N_FRAMES = 30
# ==========================================

def extract_images():
    # Create the output directory if it doesn't exist
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created directory: {OUTPUT_DIR}")

    bridge = CvBridge()
    count = 0
    saved_count = 0

    print(f"Opening bag file: {BAG_FILE}")
    print(f"Extracting images from topic: {IMAGE_TOPIC}")

    # Open the bag file
    with rosbag.Bag(BAG_FILE, 'r') as bag:
        for topic, msg, t in bag.read_messages(topics=[IMAGE_TOPIC]):
            
            # Only process 1 out of every N frames to save time and disk space
            if count % SAVE_EVERY_N_FRAMES == 0:
                try:
                    # Convert the ROS Image message to an OpenCV format
                    # 'bgr8' ensures the colors are correct for standard saving
                    cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

                    # Create a filename with padded zeros (e.g., frame_0001.png)
                    filename = os.path.join(OUTPUT_DIR, f"frame_{saved_count:04d}.png")
                    
                    # Save the image
                    cv2.imwrite(filename, cv_img)
                    saved_count += 1
                    
                except Exception as e:
                    print(f"Error extracting frame {count}: {e}")

            count += 1

            # Print progress every 100 frames so you know it hasn't frozen
            if count % 100 == 0:
                print(f"Read {count} frames... (Saved {saved_count})")

    print(f"\n✅ Done! Successfully extracted {saved_count} images to {OUTPUT_DIR}")

if __name__ == '__main__':
    extract_images()

    