# 🚗 PerturbationDrive ROS 1 Extension
[![arXiv](https://img.shields.io/badge/arXiv-2501.12269-00ff00.svg)](https://arxiv.org/abs/2501.12269)

## 📖 About This Project

This repository provides a **ROS 1 Noetic** extension for [PerturbationDrive](https://github.com/RayLights/perturbation-drive), designed specifically to apply real-time perturbations to autonomous vehicles and robotic systems. 

While the core `PerturbationDrive` library provides a powerful framework for evaluating autonomous driving models against various corruptions (such as weather changes and sensor noise), this project acts as the bridge to deploy those perturbations directly within a ROS 1 ecosystem. 

By wrapping the core library into ROS nodes, this extension allows you to easily inject disturbances into your vehicle's sensory inputs or control loops. This is essential for evaluating the robustness, safety, and fault-tolerance of your autonomous driving stack.

### ✨ Key Features
* **ROS 1 Native:** Fully integrated with ROS Noetic, utilizing standard topics and `ros_numpy` for seamless data conversion and message handling.
* **Real-Time Vehicle Perturbations:** Apply dynamic visual and physical perturbations directly to the vehicle's sensor streams (e.g., cameras, LiDAR sensors) on the fly.
* **Robustness Testing:** Systematically evaluate how well your driving algorithms handle edge cases, adverse weather, and sensor degradation.
* **Clean Architecture:** Uses the core `PerturbationDrive` repository as a Git submodule, ensuring your project stays up-to-date with upstream changes without cluttering your own codebase.

## 🛠️ Installation & Setup

### Prerequisites

Because this project relies on ROS 1, it must be run on a Linux machine.

* **OS:** Ubuntu 20.04
* **ROS:** [ROS 1 Noetic](http://wiki.ros.org/noetic/Installation/Ubuntu)
* **Environment Manager:** [Micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html)
* **System Packages:** You will need the ROS numpy bindings. Install them via `apt`:

  ```bash
  sudo apt update
  sudo apt install ros-noetic-ros-numpy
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

With your environment activated, install the required Python packages for the image pipelines:

```bash
pip install -r image_requirements.txt
```

*(Optional)* If you require running **PointPillars** (LiDAR), we recommend creating a separate environment to avoid dependency conflicts:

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

### ⚠️ Important ROS Note

Whenever you run scripts in this environment, make sure you have sourced your ROS Noetic workspace **before** activating your Micromamba environment:

```bash
source /opt/ros/noetic/setup.bash
micromamba activate ros_env
```

## 🚀 Usage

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

## Results & Citation

This repository contains the code attached to the paper "Benchmarking Image Perturbations for Testing Automated Driving Assistance Systems" by S.C. Lambertenghi, H. Leonhard, A. Stocco, published in the proceedings of the 18th IEEE International Conference on Software Testing, Verification and Validation (ICST 2025).

A preprint of the paper can be found on [arXiv](https://arxiv.org/abs/2501.12269)

If you use our work in your research, or it helps it, or if you simply like it, please cite it in your publications. 
Here is an example BibTeX entry:

```bibtex
@inproceedings{2025-Lambertenghi-ICST, 
  author = {Stefano Carlo Lambertenghi and Hannes Leonhard and Andrea Stocco},
  title = {Benchmarking Image Perturbations for Testing Automated Driving Assistance Systems},
  booktitle = {Proceedings of the 18th IEEE International Conference on Software Testing, Verification and Validation},
  series = {ICST '25},
  publisher = {IEEE},
  year = {2025}
}
```