# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import IMAGE_KEYS


def _transform(angles):
    value = np.eye(4)
    value[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    return value


BASE = _transform([0, 0, -90])
TCP = _transform([0, 180, 0])


def transform_pose(poses, *, inverse=False):
    """Convert xyz/Euler poses between Franka and model coordinate frames."""
    poses = np.asarray(poses, dtype=np.float64)
    matrices = np.zeros((len(poses), 4, 4))
    matrices[:, :3, 3] = poses[:, :3]
    matrices[:, :3, :3] = Rotation.from_euler("xyz", poses[:, 3:6]).as_matrix()
    matrices[:, 3, 3] = 1
    matrices = np.linalg.inv(BASE) @ matrices @ np.linalg.inv(TCP) if inverse else BASE @ matrices @ TCP
    return np.concatenate((matrices[:, :3, 3], Rotation.from_matrix(matrices[:, :3, :3]).as_euler("xyz")), -1)


class FrankaProcessor:
    """Translate Franka observations and actions between robot and model coordinates."""

    def __init__(self, image_sizes=None, gripper_threshold=0.5):
        if not 0 < gripper_threshold < 1:
            raise ValueError("gripper_threshold must be between zero and one")
        self.image_sizes = image_sizes or {key: [240, 320] for key in IMAGE_KEYS}
        self.gripper_scale = 0.12
        self.gripper_threshold = gripper_threshold

    @classmethod
    def from_checkpoint(cls, checkpoint, *, gripper_threshold=0.5):
        """Validate the robot convention before loading the model weights."""
        metadata = json.loads((Path(checkpoint) / "config.json").read_text())
        if metadata.get("type") != "spirit_qwen_dit_mot_cotrain":
            raise ValueError("Expected a Spirit MoT checkpoint")
        observation = metadata["observation_config"]
        if (
            metadata.get("gripper_droid2our_value") != 0.12
            or observation["state_space"] != "eef_vec"
            or observation["action_space"] != "eef_vec"
            or not observation["use_delta_pos"]
            or observation["delta_space"] != "rotary"
            or observation["gripper_first"]
            or observation["image_resize_mode"] != "resize"
            or observation["moz1_structure"] != "wholebody_without_base"
            or not observation["use_gripper_action"]
            or observation["use_stop_signal"]
            or any(value is not None for value in observation["state_mask_config"].values())
        ):
            raise ValueError("Unsupported Franka observation/action convention")
        keys = metadata["rb_image_keys"]
        sizes = {
            key: observation["wrist_image_size"] if "wrist" in key else observation["image_size"]
            for key in keys
        }
        state_dim = metadata["input_features"]["observation.state"]["shape"][0]
        action_dim = metadata["output_features"]["action"]["shape"][0]
        if (
            state_dim != 20
            or action_dim != 20
            or metadata.get("use_state") is not False
            or tuple(sizes) != IMAGE_KEYS
        ):
            raise ValueError("Unsupported Franka camera/state contract")
        return cls(sizes, gripper_threshold)

    def preprocess(self, observation):
        raw = np.asarray(observation["observation.state"], dtype=np.float32).copy()
        if raw.shape != (7,) or not np.isfinite(raw).all():
            raise ValueError("Franka state must be finite [x,y,z,rx,ry,rz,gripper], shape (7,)")
        pose = transform_pose(raw[None, :6])
        pose[:, 3:6] = Rotation.from_euler("xyz", pose[:, 3:6]).as_rotvec()
        raw[6] = (1.0 - raw[6]) * self.gripper_scale
        state = np.concatenate(
            (
                pose[0],
                [raw[6]],
                -pose[0, :1],
                pose[0, 1:],
                np.asarray([self.gripper_scale], dtype=np.float32),
                np.zeros(6),
            )
        ).astype(np.float32)
        result = {"observation.state": state}
        for key, (height, width) in self.image_sizes.items():
            image = np.asarray(observation[key])
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
                raise ValueError(f"{key} must be nonempty RGB uint8 HWC")
            if image.shape[:2] != (height, width):
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
            result[key] = np.ascontiguousarray((image.astype(np.float32) / 255).transpose(2, 0, 1))
        return result

    def postprocess(self, actions, physical_state):
        actions = np.asarray(actions, dtype=np.float32)
        state = np.asarray(physical_state, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] < 7 or not np.isfinite(actions).all():
            raise ValueError("Model actions must be finite [horizon, >=7]")
        xyz = actions[:, :3] + state[:3]
        rot = (Rotation.from_rotvec(actions[:, 3:6]) * Rotation.from_rotvec(state[3:6])).as_euler("xyz")
        poses = transform_pose(np.concatenate((xyz, rot), -1), inverse=True)
        gripper = actions[:, 6].copy()
        for index in range(len(gripper)):
            gripper[index] = 1.0 - gripper[index] / self.gripper_scale
            gripper[index] = float(gripper[index] > self.gripper_threshold)
        return np.concatenate((poses, gripper[:, None]), -1)
