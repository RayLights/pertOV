# PertOV: Replication Package of *Real-World Perturbation Testing of Autonomous Driving Systems*

## About This Repository

This repository contains the replication package for the paper *Real-World Perturbation Testing of Autonomous Driving Systems*. It provides the ROS 1 Noetic integration required to reproduce the paper’s perturbation-based testing workflow across model-level, hardware-in-the-loop (HiL), and vehicle-in-the-loop (ViL) evaluation.

Built on top of `PerturbationDrive`, PertOV extends the original image-based framework with ROS-native execution, real-time perturbation injection, and support for both camera and LiDAR streams. It enables perturbations to be applied directly to recorded or live sensor data within a ROS 1 ecosystem, without requiring modifications to the autonomous driving system under test.

More specifically, the repository supports replication of the paper’s three testing modalities:

- **Model-level testing:** perturbations are applied offline to recorded sensor data
- **Hardware-in-the-loop (HiL) testing:** recorded ROS messages are replayed through the onboard compute stack to measure runtime feasibility
- **Vehicle-in-the-loop (ViL) testing:** perturbations are injected online during closed-loop driving on a physical vehicle

## Purpose

Autonomous driving systems must remain robust under rare and adverse conditions, but such scenarios are difficult to capture systematically in real-world datasets. PertOV brings perturbation-based robustness testing into ROS, enabling controlled evaluation of camera- and LiDAR-based driving systems under realistic deployment conditions.

## Key Features

- **ROS 1 Noetic integration:** native ROS nodes for subscribing to sensor topics, applying perturbations, and republishing modified messages
- **Camera and LiDAR support:** unified execution of perturbations across both sensing modalities
- **Real-time perturbation injection:** online application of perturbations to live or replayed sensor streams
- **Cross-level evaluation:** support for model-level, HiL, and real-world ViL testing
- **Replication-ready artifact:** includes the framework, both ADS implementations, evaluation scripts, datasets, and Docker containers


## Dataset

The complete dataset used in the study exceeds **600 GB**. During the review process, we provide the portions required to reproduce the model-level and HiL experiments (RQ1 and RQ2). For the on-vehicle experiments (RQ3 and RQ4), we provide only the processed data, since the raw recordings were collected on a public street and cannot be fully shared. To ensure transparency and reproducibility, we also release the code used to process these data and generate the reported results. The full raw dataset will be released only where legally and ethically possible after publication.


## Installation & Setup

### Prerequisites

Because this project relies on ROS 1, it must be run on a Linux machine.

* **OS:** Ubuntu 20.04
* **ROS:** [ROS 1 Noetic](http://wiki.ros.org/noetic/Installation/Ubuntu)
* **Environment Manager:** [Micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html)
* **System Packages:** You will need the ROS bindings. Install them via `apt`:

  ```bash
  sudo apt update
  sudo apt install ros-noetic-ros-numpy
  sudo apt install ros-noetic-jsk-recognition-msgs
  ```
*Alternatively, clone the [ros_numpy](https://github.com/eric-wieser/ros_numpy) repo and place it next to the nodes. Path adjustments are then necessary.*

### 1. Extract the Repository

Extract the provided .zip file for this submission and navigate into the root directory:

```bash
unzip ASE2026-F55D.zip
cd ASE2026-F55D
```

### 2. Create the Virtual Environment

We use Micromamba to keep our dependencies isolated and avoid conflicting with system-level ROS Python packages.

Create and activate a new environment using Python 3.8.10 (the native version for Ubuntu 20.04):

```bash
micromamba create -n ros_env python=3.8.10
micromamba activate ros_env
```

### 3. Install Dependencies

With your environment activated, install the required Python packages:

```bash
pip install -r requirements.txt
```

*(Optional)* If you require running **PointPillars** (An extra LiDAR SUT), we recommend creating a separate environment to avoid dependency conflicts:

```bash
micromamba create -n lidar_env python=3.8.10
micromamba activate lidar_env
pip install -r LiDAR_requirements.txt
```

### 4. Install PerturbationDrive 

To ensure the PerturbationDrive library is correctly linked to your Python environment, install it locally from the folder:

```bash
# Navigate into the folder and install it in editable mode
cd perturbation-drive
pip install -e .
cd ..
```

### Important ROS Note

Whenever you run scripts in this environment, make sure you have sourced your ROS Noetic workspace **before** activating your Micromamba environment:

```bash
source /opt/ros/noetic/setup.bash
micromamba activate ros_env
```

## Data and Models Download

Due to GitHub's file size limits, the datasets (rosbags, point clouds, images) and the trained System Under Test (SUT) models are hosted on Google Drive. 

Inside the repository, you will find `.txt` files containing the direct Google Drive links. Please download the files from these links and extract/place them in their respective directories before running the replication scripts:

**1. SUT Models (System Under Test)**
* `SUT/DAVE2.txt` Download the DAVE2 model and place it in the `SUT/` folder.
* `SUT/PointPillars.txt` Download the PointPillars model and place it in the `SUT/` folder.

**2. Datasets**
* `data/bag.txt` Download the ROS bag.
* `data/bag_images.txt` Download the extracted nominal images.
* `data/bag_pointcloud.txt` Download the extracted nominal point clouds.

*Note: We rely on manual downloads rather than automated scripts (like `gdown`) to prevent Google Drive rate-limiting and quota errors during replication.*


## Usage

Before running any nodes, ensure you have your ROS environment sourced, your Catkin workspace built, and your Python environment activated.

### 1. Source and Activate
Open a new terminal and prepare your environment:

```bash
# Source base ROS
source /opt/ros/noetic/setup.bash

# Source your local workspace (adjust path if needed)
source devel/setup.bash

# Activate the desired environment (ros_env or lidar_env)
micromamba activate ros_env
```

### 2. Running and Visualizing the Perturbation Node

Running the Python nodes directly alongside a standard ROS workflow:
1. Start `roscore` in a separate terminal.
2. Play your bag file: `rosbag play -l <bagname>`
3. Open `rviz` (using the correct topics like `velodyne_points` to visualize pointclouds or `image_raw` for camera output).
4. Run your desired node directly:
   ```bash
   python img_node.py
   # or
   python lidar_node.py
   ```

**Available Perturbations:**
*(Note: Refer to the PerturbationDrive documentation for the full list of supported corruptions, such as `rain`, `snow`, `frost`, `motion_blur`, `gaussian_noise`, etc.)*

## How to Reproduce the Results

**Important Note on Execution:** Please ensure your terminal is opened in the **root directory** of this repository before running any scripts. All relative file paths for datasets and models are configured to run from the root.

### RQ1: Model-Level Evaluation (CAMERA)
To evaluate the isolated Dave2 model against the perturbed datasets, run:

1. Extract the data from ROS bags (Optional):

```bash
python Model-level/RQ1_CAMERA_1_extract_data_from_bag.py
```

2. Execute CAMERA Dave2 perturbations and predictions:

```bash
python Model-level/RQ1_CAMERA_2_evaluate_model.py
```

3. Perform results renaming to match paper:

```bash
python Model-level/RQ1_CAMERA_3_prepare_data_for_table.py
```

*(Note: Ensure you have placed the downloaded DAVE2 model in the `SUT_weights/` directory as per the download instructions above. Also that the extracted images are available, either through download or by extracting from the bag).*

### RQ1: Model-Level Evaluation (LiDAR)
To evaluate the isolated Autoware Mini object detector against the perturbed datasets, run:

1. Extract the data from ROS bags (Optional):

```bash
python Model-level/RQ1_LIDAR_1_extract_data_from_bag.py
```

2. Generate LiDAR perturbations:

```bash
python Model-level/RQ1_LIDAR_2_perturb_data.py
```

3. Execute LiDAR AWMini predictions on nominal pointclouds:

```bash
python Model-level/RQ1_LIDAR_3_evaluate_awmini_nominal.py
```

4. Execute LiDAR AWMini predictions on perturbed pointclouds:

```bash
python Model-level/RQ1_LIDAR_4_evaluate_awmini_on_perturbed.py
```

6. Perform results merging:

```bash
python Model-level/RQ1_LIDAR_5_extract_results_csv.py
```

6. Perform results renaming to match paper:

```bash
python Model-level/RQ1_LIDAR_6_prepare_data_for_table.py
```

*(Note: Ensure the extracted LiDAR poinclouds are available, either through download or by extracting from the bag).*


### RQ2: Hardware-in-the-Loop (HiL) Benchmarking
To measure the computational overhead and latency introduced by the image and LiDAR perturbation nodes on the physical hardware, run:

```bash
python HiL/RQ2_CAMERA_1_benchmark_perturbations.py
python HiL/RQ2_LIDAR_1_benchmark_perturbations.py
```

And then to process the data to have the same naming as in the paper:

```bash
python HiL/RQ2_CAMERA_2_process_data_for_table.py
python HiL/RQ2_LIDAR_2_process_data_for_table.py
```

### RQ3 On-Vehicle Testing & Trajectory Analysis

Replicating these experiments requires a ROS-enabled vehicle capable of running the perturbation nodes and recording the resulting data with `rosbag record`.
Please refer to the Vehicle-code folder for further details.

1. To process the ROS bags from the full system on-vehicle tests and extract the trajectories run:

Camera:

```bash
python On-vehicle/rq3/RQ3_CAMERA_1_extract_data_from_bag.py
```

LiDAR:

```bash
python On-vehicle/rq3/RQ3_LIDAR_1_extract_data_from_bag.py
```

2. To process and rename the behaviour data to follow the paper's perturbation names run:

Camera:

```bash
python On-vehicle/rq3/RQ3_CAMERA_2_prepare_data_for_table.py
```

LiDAR:

```bash
python On-vehicle/rq3/RQ3_LIDAR_2_prepare_data_for_table.py
```

3. To process and rename the failure data to follow the paper's perturbation names run:

Camera:

```bash
python On-vehicle/rq3/RQ3_CAMERA_3_prepare_failures_for_table.py
```

LiDAR:

```bash
python On-vehicle/rq3/RQ3_LIDAR_3_prepare_failures_for_table.py
```

### RQ3 Qualitative-analysis

To obtain the data used in the Qualitative analysis section please run:
```bash
python On-vehicle/rq3/RQ3_qualitative_results.py
```

### RQ4 Fine-tuning

1. To process the BAGs data please run:

```bash
python On-vehicle/rq4/RQ4_finetuning_1_extract_data_from_bag.py
```

2. To obtain all results and the analysis used in the paper for Fine-tuning experiments please run:

```bash
python On-vehicle/rq4/RQ4_finetuning_2_generate_table.py
```

###  Results & Outputs
Running the scripts above will generate the final result CSVs under the `replication/` directory:

- `replication/generated_data/rq1-Model-level/CAMERA_results_paper_names.csv`
- `replication/generated_data/q1-Model-level/LIDAR_results_paper_names.csv`
- `replication/generated_data/rq2-HiL/CAMERA_benchmark_paper_names.csv`
- `replication/generated_data/rq2-HiL/LIDAR_benchmark_paper_names.csv`
- `replication/On-vehicle/rq3/generated_data/RQ3_CAMERA_trajectories_export_paper_names.csv`
- `replication/On-vehicle/rq3/generated_data/RQ3_CAMERA_failures_paper_names.csv`
- `replication/On-vehicle/rq3/generated_data/RQ3_LIDAR_trajectories_export_paper_names.csv`
- `replication/On-vehicle/rq3/generated_data/RQ3_LIDAR_failures_paper_names.csv`
- `replication/On-vehicle/rq4/generated_data/RQ4_trajectories_export.csv`
These CSV files contain the raw data used to generate the charts and tables presented in the paper.
