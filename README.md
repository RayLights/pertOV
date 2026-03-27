# PertOV - Perturbations On-Vehicle 

## About This Project

This repository provides a **ROS 1 Noetic** extension for [PerturbationDrive](https://github.com/RayLights/perturbation-drive), designed specifically to apply real-time perturbations to autonomous vehicles and robotic systems. 

While the core `PerturbationDrive` library provides a framework for evaluating autonomous driving models against various corruptions (such as weather changes and sensor noise), this project acts as the bridge to deploy those perturbations directly within a ROS 1 ecosystem. 

By wrapping the core library into ROS nodes, this extension allows you to easily inject disturbances into your vehicle's sensory inputs or control loops. This is essential for evaluating the robustness, safety, and fault-tolerance of your autonomous driving stack.

### Key Features
* **ROS 1 Native:** Fully integrated with ROS Noetic, utilizing standard topics and `ros_numpy` for seamless data conversion and message handling.
* **Real-Time Vehicle Perturbations:** Apply dynamic visual and physical perturbations directly to the vehicle's sensor streams (e.g., cameras, LiDAR sensors) on the fly.
* **Robustness Testing:** Systematically evaluate how well your driving algorithms handle edge cases, adverse weather, and sensor degradation.
* **Clean Architecture:** Uses the core `PerturbationDrive` repository as a Git submodule, ensuring your project stays up-to-date with upstream changes without cluttering your own codebase.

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
*Alternatively, clone the [ros_numpy](https://github.com/eric-wieser/ros_numpy) repo and place it next to the nodes.*

### 1. Clone the Repository

This project uses [PerturbationDrive](https://github.com/RayLights/perturbation-drive) as a Git submodule. To clone this repository and initialize the submodule at the same time, use the `--recurse-submodules` flag:

```bash
git clone --recurse-submodules https://github.com/RayLights/pertOV.git
cd pertOV
```

*(If you already cloned it normally without the flag, you can fetch the submodule by running: `git submodule update --init --recursive`)*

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

*(Optional)* If you require running **PointPillars** ( LiDAR SUT), we recommend creating a separate environment to avoid dependency conflicts:

```bash
micromamba create -n lidar_env python=3.8.10
micromamba activate lidar_env
pip install -r LiDAR_requirements.txt
```

### 4. Install PerturbationDrive (Submodule)

To ensure the PerturbationDrive library is correctly linked to your Python environment, install it locally from the submodule folder:

```bash
# Navigate into the submodule and install it in editable mode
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
*(Note: Refer to the [PerturbationDrive](https://github.com/ast-fortiss-tum/perturbation-drive) documentation for the full list of supported corruptions, such as `rain`, `snow`, `frost`, `motion_blur`, `gaussian_noise`, etc.)*

