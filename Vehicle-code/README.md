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

The nodes expect an input image topic named:

***"/gmsl_camera/front_narrow/image_raw"***

And will publish a command topic of type:

***"/cmd/steering_target"***

If you need to change the topic names please refer to the ***OPT*** comment under each guide step

### 1.A. Start container roscore(with localhost)

```bash
"$HOME/Docker_containers/Run_docker_dave2"
```

```bash
roscore
```

### 1.B. Access a remote ROSCORE
If the roscore is on a remote machine please update docker launch script with:
```bash
  -e ROS_MASTER_URI=http://xxx:11311 \
  -e ROS_IP=yyy \
```

where xxx is the roscore ip

and yyy is your machine ip


### 2. Plain Dave2 experiments (Unperturbed)

1. Start docker:

```bash
"$HOME/Docker_containers/Run_docker_dave2"
```


2. Launch the Dave2 Node:

```bash
"python dave2_nodes/dave2_param_crop_resize.py"
```


***OPT*** This node is standalone, please change in this script both input and output topic as required.

### 3. Perturbed Dave2 experiments
1. Start docker:

```bash
"$HOME/Docker_containers/Run_docker_dave2"
```

2. Launch the Perturbation Node:

```bash
"python perturbation_nodes/live_img_perturbations.py"
```

***OPT*** This node ingests the unperturbed images and republishes perturbed ones, please change only the input image topic if necessary.

3. Launch the Dave2 Node:

```bash
"python dave2_nodes/dave2_param_crop_resize_withpert.py"
```

***OPT*** This node ingests the perturbed images and publishes driving commands, please change only the output command topic if necessary.

### 4. Fine-tuning Dave2 experiments
1. Start docker:

```bash
"$HOME/Docker_containers/Run_docker_dave2"
```

3. Launch the Dave2-finetuned Node:

```bash
"python dave2_nodes/dave2_param_crop_resize_finetuned.py"
```

***OPT*** This node is standalone, please change in this script both input and output topic as required.