import os
import cv2
import csv
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from perturbationdrive import ImagePerturbation

# ==========================================
#           USER CONFIGURATION
# ==========================================
MODEL_PATH = "SUT_weights/final.h5" 
IMAGE_DIR = "data/30th_extracted_frames" # Folder containing your test images
OUTPUT_CSV = "replication/Model-level/generated_data/dave2_results.csv"

# Dave2 Constants
FIXED_THROTTLE = True
STEERING = 0

# Image Preprocessing Constants
crop_top = 204
crop_bottom = 35
target_h, target_w = 66, 200

# Combined list of all your image perturbations
PERTURBATION_NAMES = [
    "gaussian_noise", "poisson_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", 
    "zoom_blur", "increase_brightness", "decrease_brightness", "contrast", "elastic", "pixelate", "jpeg_filter", "shear_image", 
    "translate_image", "scale_image", "rotate_image", "fog_mapping", "splatter_mapping",
    "dotted_lines_mapping", "zigzag_mapping", "canny_edges_mapping", "speckle_noise_filter",
    "false_color_filter", "high_pass_filter", "low_pass_filter", "phase_scrambling",
    "histogram_equalisation", "reflection_filter", "white_balance_filter", "sharpen_filter",
    "grayscale_filter", "posterize_filter", "cutout_filter", "sample_pairing_filter", "gaussian_blur",
    "saturation_filter", "saturation_decrease_filter", "fog_filter", "frost_filter", "snow_filter", "object_overlay",
    
    "static_rain_filter", "static_lightning_filter", "static_smoke_filter", "static_sun_filter", "static_snow_filter",
    "static_object_overlay", 

    "dynamic_rain_filter", "dynamic_raindrop_filter", "dynamic_object_overlay", "dynamic_sun_filter",
    "dynamic_lightning_filter", "dynamic_smoke_filter","dynamic_snow_filter"
]


# ==========================================
#           DAVE2 PREPROCESSING
# ==========================================
def preprocess_image(img):
    """
    Crops and resizes the image exactly as Dave2 was trained.
    Input:  OpenCV BGR image (H=503, W=800)
    Output: float32 array (1, 66, 200, 3)
    """
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    width, height = pil_img.size
    pil_img = pil_img.crop((0, crop_top, width, height - crop_bottom))
    pil_img = pil_img.resize((target_w, target_h), Image.BILINEAR)

    x = np.asarray(pil_img, dtype=np.float32) 
    x = np.expand_dims(x, axis=0)

    return x

def predict_steering(model, img):
    """ Runs the preprocessed image through Dave2 and returns the steering angle """
    x = preprocess_image(img)
    
    # Handle dual-input models (Image + Speed)
    if isinstance(model.input, list) and len(model.input) == 2:
        speed = np.array([[0.0]], dtype=np.float32)
        outputs = model.predict([x, speed], verbose=0)
    else:
        outputs = model.predict(x, verbose=0)

    # Extract steering prediction
    steering = outputs[0][STEERING] if outputs.shape[1] > 0 else 0.0
    return float(steering)

# ==========================================
#           MAIN EVALUATION LOOP
# ==========================================
def run_evaluation():
    print(f"Loading Dave2 model from {MODEL_PATH}...")
    model = load_model(MODEL_PATH, compile=False)
    
    # 1. Load the salvaged progress to figure out the missing 1.8%
    completed_tests = set()
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    if os.path.exists(OUTPUT_CSV):
        import pandas as pd
        df_saved = pd.read_csv(OUTPUT_CSV)
        for _, row in df_saved.iterrows():
            # Add (image_name, perturbation, intensity) to the completed set
            completed_tests.add((row['image_name'], row['perturbation'], int(row['intensity'])))
        print(f"\n[INFO] Loaded {len(completed_tests):,} completed tests from '{OUTPUT_CSV}'.")
        
    image_files = [f for f in os.listdir(IMAGE_DIR) if f.endswith(('.png', '.jpg', '.jpeg'))]
    if not image_files:
        print(f"No images found in {IMAGE_DIR}!")
        return

    print(f"[INFO] The script will only process the missing {(len(image_files)*55*5) - len(completed_tests)} combinations.\n")
    
    # 2. Setup CSV Writer in APPEND mode ('a') so we don't overwrite the salvaged data
    csv_file = open(OUTPUT_CSV, 'a', newline='')
    csv_writer = csv.writer(csv_file)
    
    # Only write the header if the file was completely empty/new
    if len(completed_tests) == 0:
        csv_writer.writerow(['image_name', 'perturbation', 'intensity', 'clean_steering', 'perturbed_steering', 'absolute_error'])

    # 3. Standard Evaluation Loop
    for pert_name in PERTURBATION_NAMES:
        
        # OPTIMIZATION: If all 640 tests for this perturbation are already in the CSV, don't even load it!
        tests_done_for_this_pert = sum(1 for test in completed_tests if test[1] == pert_name)
        if tests_done_for_this_pert == (len(image_files) * 5):
            print(f"--- Skipping {pert_name} (100% Complete) ---")
            continue
            
        print(f"\n--- Resuming Perturbation: {pert_name} ---")
        
        try:
            sample_img = cv2.imread(os.path.join(IMAGE_DIR, image_files[0]))
            perturber = ImagePerturbation(funcs=[pert_name], image_size=(sample_img.shape[0], sample_img.shape[1]))
        except Exception as e:
            print(f"  [!] Failed to load {pert_name}. Skipping. Error: {e}")
            continue

        for intensity in range(5):
            for img_filename in image_files:
                
                # --- THE RESUME CHECK ---
                # If this specific combo is in our salvaged CSV, skip it instantly!
                if (img_filename, pert_name, intensity) in completed_tests:
                    continue
                # ------------------------

                img_path = os.path.join(IMAGE_DIR, img_filename)
                clean_image = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
                
                if clean_image is None:
                    continue
                
                clean_steer = predict_steering(model, clean_image)

                test_image = clean_image.copy()
                perturbed_img = perturber.perturbation(test_image, pert_name, intensity)
                
                if perturbed_img.dtype in [np.float32, np.float64]:
                    if perturbed_img.max() <= 1.0:
                        perturbed_img = (perturbed_img * 255).astype(np.uint8)
                    else:
                        perturbed_img = perturbed_img.astype(np.uint8)
                elif perturbed_img.dtype != np.uint8:
                    perturbed_img = perturbed_img.astype(np.uint8)

                perturbed_steer = predict_steering(model, perturbed_img)
                abs_error = abs(clean_steer - perturbed_steer)

                # Write the missing data directly to the end of the salvaged CSV
                csv_writer.writerow([img_filename, pert_name, intensity, clean_steer, perturbed_steer, abs_error])
                csv_file.flush()

    csv_file.close()
    print(f"\n✅ Evaluation 100% complete! All gaps filled in {OUTPUT_CSV}")

if __name__ == '__main__':
    # Disable GPU if TF is complaining about CUDA drivers (optional, keeps terminal clean)
    os.environ['CUDA_VISIBLE_DEVICES'] = '0' 
    run_evaluation()