"""The perturbations must not change the image, points or pose of the caller."""

import numpy as np
import pytest

from perturbationdrive.imageperturbations import ImagePerturbation
from perturbationdrive.lidarperturbations import LidarPerturbation


@pytest.mark.parametrize("name", ["cutout_filter", "impulse_noise", "object_overlay"])
def test_image_is_not_changed(name):
    image = np.random.default_rng(0).integers(1, 255, (240, 320, 3), dtype=np.uint8)
    before = image.copy()
    result = ImagePerturbation(funcs=[name], image_size=(240, 320)).perturbation(image, name, 4)
    assert np.array_equal(image, before)
    assert not np.array_equal(result, before)


@pytest.mark.parametrize("name", ["impulse_noise_lidar", "lidar_crosstalk_noise", "scene_glare_noise", "pts_motion"])
def test_points_are_not_changed(name):
    points = np.random.default_rng(0).uniform(-30, 30, (2000, 4)).astype(np.float32)
    before = points.copy()
    LidarPerturbation(funcs=[name]).perturbation(points, name, 2)
    assert np.array_equal(points, before)


def test_spatial_alignment_noise_moves_the_points():
    name = "spatial_alignment_noise"
    pose = np.eye(4)
    pose[:3, 3] = [100.0, 50.0, 0.0]
    np.random.seed(0)
    noisy = LidarPerturbation(funcs=[name]).perturbation(pose, name, 4)
    error = np.linalg.inv(pose) @ noisy
    assert not np.allclose(error, np.eye(4))
