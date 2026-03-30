# Installation steps (TO BE DONE ON A COMPUTER WHICH HAS ACCESS TO A VEHICLE ROSCORE)

### 1. Download the package

Download the `move_HOME.zip` package from:

`https://drive.google.com/drive/folders/1JSvEk56oVM8IQr2iA0amk3YO0hNa9det?usp=sharing`

### 2. Unzip the package

```bash
unzip move_HOME.zip
```

### 3. Move the provided folders into your home directory

```bash
mv move_HOME/Docker_containers "$HOME/"
mv move_HOME/ROS1_container_data "$HOME/"
```

### 4. Create the required helper files/folders

```bash
mkdir -p "$HOME/ROS1_container_data/.nv"
touch "$HOME/ROS1_container_data/.bashrc"
```

### 5. Load the Docker image

```bash
gunzip -c "$HOME/Docker_containers/ros-noetic-tf213-cuda118-devel.tar.gz" | docker load
```

### 6. Make the launcher executable

```bash
chmod +x "$HOME/Docker_containers/Run_docker_dave2"
```

### 7. Enter the container manually for the first-time setup

```bash
xhost +

docker run -it --net=host \\
  --gpus all \\
  -e DISPLAY \\
  -e QT_X11_NO_MITSHM=1 \\
  -e CUDA_CACHE_DISABLE=0 \\
  -e CUDA_CACHE_PATH=/ros_ws/.nv/ComputeCache \\
  -e CUDA_CACHE_MAXSIZE=2147483648 \\
  -v "$HOME/ROS1_container_data/.nv:/ros_ws/.nv" \\
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \\
  -v "$HOME/ROS1_container_data:/ros_ws" \\
  -w /ros_ws \\
  ros-noetic-tf213-cuda118-devel \\
  bash
```

### 8. Inside the container, create the Python virtual environment

```bash
python3.8 -m venv /ros_ws/venv38
source /ros_ws/venv38/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r /ros_ws/requirements.txt
exit
```

### 9. Run the container normally from now on

```bash
"$HOME/Docker_containers/Run_docker_dave2"
```

### 10. Inside `ROS1_container_data`, unzip the node folders

unzip:

- `dave2_nodes`
- `perturbation_nodes`

so they are available directly inside:

```bash
$HOME/ROS1_container_data
```

# Execute Dave2 experiments

### 1. Start container roscore(with localhost)

```bash
"$HOME/Docker_containers/Run_docker_dave2"
```

```bash
roscore
```

### OPTIONAL:
If the roscore is on a remote machine please update docker launch script with:
```bash
  -e ROS_MASTER_URI=http://xxx:11311 \
  -e ROS_IP=yyy \
```

where xxx is the roscore ip

and yyy is your machine ip


### 2. Start a second container with the required nodes

```bash
"$HOME/Docker_containers/Run_docker_dave2"
```

now use python x.py to start the dave2 and perturbation nodes