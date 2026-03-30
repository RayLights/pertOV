#!/usr/bin/env python3
import os
import rosbag
import numpy as np
import json
import sensor_msgs.point_cloud2 as pc2

# ==========================================
#            USER CONFIGURATION
# ==========================================
BAG_FILE = "data/Copy of 2025-11-07-11-34-46_fixed.bag"                      
OUTPUT_DIR = "data/30th_extracted_frames/"                   

# Topics to extract
LIDAR_TOPIC = "/velodyne_points"
GROUND_TOPIC = "/points_ground"
NO_GROUND_TOPIC = "/points_no_ground"
ODOM_TOPIC = "/odom"
BBOX_TOPIC = "/detected_objects_bboxes"

# Frequency Control
SAVE_EVERY_N_FRAMES = 5  # Set to 5 because hz frame rate
# ==========================================

def extract_all_topics():
    # Create the folder structure
    subdirs = {
        "velodyne_points": os.path.join(OUTPUT_DIR, "velodyne_points"),
        "points_ground": os.path.join(OUTPUT_DIR, "points_ground"),
        "points_no_ground": os.path.join(OUTPUT_DIR, "points_no_ground"),
        "odom": os.path.join(OUTPUT_DIR, "odom"),
        "bboxes": os.path.join(OUTPUT_DIR, "bboxes")
    }

    for path in subdirs.values():
        if not os.path.exists(path):
            os.makedirs(path)
            print(f"Created: {path}")

    print(f"Opening bag file: {BAG_FILE}")

    # Caching variables for synchronization
    latest_ground = None
    latest_no_ground = None
    # Caching variables for synchronization
    latest_ground = None
    latest_no_ground = None
    
    # Initialize these with empty defaults so Frame 0000 always has a file
    latest_odom = {
        "position": {"x": 0.0, "y": 0.0, "z": 0.0},
        "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}
    }
    latest_bbox = {"boxes": []} # Frame 0000 will now save an empty box list instead of nothing
    
    lidar_count = 0
    saved_count = 0

    # Helper to convert PC2 to Numpy
    def pc2_to_numpy(msg):
        # We include 'ring' as it's required for the high-fidelity weather sims
        point_gen = pc2.read_points(msg, field_names=("x", "y", "z", "intensity", "ring"), skip_nans=True)
        return np.array(list(point_gen), dtype=np.float32)

    with rosbag.Bag(BAG_FILE, 'r') as bag:
        # We iterate through all relevant topics
        topics = [LIDAR_TOPIC, GROUND_TOPIC, NO_GROUND_TOPIC, ODOM_TOPIC, BBOX_TOPIC]
        
        for topic, msg, t in bag.read_messages(topics=topics):
            
            # --- 1. CACHE METADATA & SPLIT CLOUDS ---
            if topic == GROUND_TOPIC:
                latest_ground = pc2_to_numpy(msg)
            
            elif topic == NO_GROUND_TOPIC:
                latest_no_ground = pc2_to_numpy(msg)

            elif topic == ODOM_TOPIC:
                latest_odom = {
                    "position": {"x": msg.pose.pose.position.x, "y": msg.pose.pose.position.y, "z": msg.pose.pose.position.z},
                    "orientation": {"x": msg.pose.pose.orientation.x, "y": msg.pose.pose.orientation.y, "z": msg.pose.pose.orientation.z, "w": msg.pose.pose.orientation.w}
                }

            elif topic == BBOX_TOPIC:
                boxes = []
                for box in msg.boxes:
                    boxes.append({
                        "position": {"x": box.pose.position.x, "y": box.pose.position.y, "z": box.pose.position.z},
                        "dimensions": {"x": box.dimensions.x, "y": box.dimensions.y, "z": box.dimensions.z},
                        "orientation": {"x": box.pose.orientation.x, "y": box.pose.orientation.y, "z": box.pose.orientation.z, "w": box.pose.orientation.w}
                    })
                latest_bbox = {"boxes": boxes}

            # --- 2. TRIGGER SAVE ON RAW LIDAR FRAME ---
            elif topic == LIDAR_TOPIC:
                if lidar_count % SAVE_EVERY_N_FRAMES == 0:
                    # Synchronization check: Ensure we have at least ground/no_ground before saving
                    if latest_ground is None or latest_no_ground is None:
                        lidar_count += 1
                        continue

                    file_prefix = f"{saved_count:04d}.npy"
                    json_prefix = f"{saved_count:04d}.json"

                    try:
                        # Save Point Clouds
                        raw_points = pc2_to_numpy(msg)
                        np.save(os.path.join(subdirs["velodyne_points"], file_prefix), raw_points)
                        np.save(os.path.join(subdirs["points_ground"], file_prefix), latest_ground)
                        np.save(os.path.join(subdirs["points_no_ground"], file_prefix), latest_no_ground)

                        # Save Odom
                        if latest_odom:
                            with open(os.path.join(subdirs["odom"], json_prefix), 'w') as f:
                                json.dump(latest_odom, f)

                        # Save BBoxes
                        if latest_bbox:
                            with open(os.path.join(subdirs["bboxes"], json_prefix), 'w') as f:
                                json.dump(latest_bbox, f)

                        saved_count += 1
                    except Exception as e:
                        print(f"Error saving frame {saved_count}: {e}")

                lidar_count += 1
                if lidar_count % 100 == 0:
                    print(f"Processed {lidar_count} raw LiDAR frames... Saved {saved_count} sync sets.")

    print(f"\n✅ Done! Successfully extracted {saved_count} synchronized sets to {OUTPUT_DIR}")

if __name__ == '__main__':
    extract_all_topics()