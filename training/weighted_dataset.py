# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

"""Weighted frame sampling for LeRobot v2.1 recordings with separate Moz1 motor channels."""

import bisect
import json
import math
import random
from functools import lru_cache, partial
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.spatial.transform import Rotation
from torch.utils.data import ConcatDataset, DataLoader, Sampler, default_collate

from model.modeling_spirit import MinMax
from model.processing import prepare_batch, resize_image

from .dataset import EpisodeDataset
from .transforms import ImageTransforms, ImageTransformsConfig

_COMPONENTS = (("leftarm", 0), ("rightarm", 7), ("torso", 14))
_UNKNOWN_LABELS = (
    "unknown",
    "cannot annotate",
    "unable to annotate",
    "unable to label",
    "default",
    "无法标注",
)


def _cam_high_roi(observation):
    if not observation.get("use_cam_high_pitch_correction"):
        return None
    mode = observation.get("cam_high_pitch_crop_mode", "fixed").lower()
    if mode == "none":
        return (0, 0, 1280, 1408)
    if mode != "fixed":
        raise ValueError(f"Unknown cam_high pitch crop mode: {mode}")
    top, left, height, width = observation.get("cam_high_pitch_roi", (390, 214, 890, 979))
    if not (0 <= top < top + height <= 1280 and 0 <= left < left + width <= 1408):
        raise ValueError("cam_high_pitch_roi must fit the 1408 x 1280 calibration image")
    return top, left, height, width


@lru_cache(maxsize=16)
def _cam_high_map(input_size, output_size, roi, pitch_delta):
    """Map output pixel centers back to the calibrated Moz1 head camera."""
    height, width = input_size
    out_h, out_w = output_size
    top, left, roi_h, roi_w = roi
    sx, sy = width / 1408, height / 1280
    dtype = np.float32 if pitch_delta is None else np.float64
    y, x = np.indices(output_size, dtype=dtype)
    x = (x + 0.5) * (roi_w * sx / out_w) - 0.5 + left * sx
    y = (y + 0.5) * (roi_h * sy / out_h) - 0.5 + top * sy
    grid = np.stack((x, y), axis=-1)
    if pitch_delta is None:
        return grid

    intrinsics = np.array([[517.16 * sx, 0, 703.78 * sx], [0, 517.18 * sy, 641.31 * sy], [0, 0, 1]])
    distortion = np.array([0.0919, -0.0033, -0.0143, 0.0034])
    rays = cv2.fisheye.undistortPoints(grid.reshape(-1, 1, 2), intrinsics, distortion).reshape(-1, 2)
    cos, sin = np.cos(pitch_delta), np.sin(pitch_delta)
    depth = sin * rays[:, 1] + cos
    valid = depth > 1e-8
    rotated = np.zeros_like(rays)
    rotated[valid, 0] = rays[valid, 0] / depth[valid]
    rotated[valid, 1] = (cos * rays[valid, 1] - sin) / depth[valid]
    grid = cv2.fisheye.distortPoints(rotated[:, None, :], intrinsics, distortion)
    grid = grid.reshape(out_h, out_w, 2).astype(np.float32)
    x, y = grid[..., 0], grid[..., 1]
    valid = valid.reshape(output_size) & (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    grid[~valid] = -1
    return grid


def _matrices(poses):
    poses = np.atleast_2d(poses)
    matrices = np.tile(np.eye(4), (len(poses), 1, 1))
    matrices[:, :3, 3] = poses[:, :3]
    matrices[:, :3, :3] = Rotation.from_rotvec(poses[:, 3:]).as_matrix()
    return matrices


def _poses(matrices):
    rotations = Rotation.from_matrix(matrices[:, :3, :3]).as_rotvec()
    return np.concatenate((matrices[:, :3, 3], rotations), axis=-1)


def _motor_chunk(table, *, rotary=False):
    """Pack parent-frame state, checkpoint-specific pose deltas and absolute gripper positions."""

    def column(key):
        # The original row reader first converted Python lists to float32 tensors.
        return np.asarray(table[key].to_pylist(), dtype=np.float32)

    state = np.zeros(20, dtype=np.float32)
    action = np.zeros((len(table), 20), dtype=np.float32)
    mask = np.ones(20, dtype=bool)
    explicit_frames = "torso_state_parent_cart_pos" in table.column_names
    state_frame = "parent_cart_pos" if explicit_frames else "cart_pos"
    action_frame = "base_cart_pos" if explicit_frames and not rotary else state_frame
    for component, offset in _COMPONENTS:
        parent_pose = column(f"{component}_state_{state_frame}")[0]
        state[offset : offset + 6] = parent_pose
        target_key = f"{component}_cmd_{action_frame}"
        if explicit_frames and target_key not in table.column_names:
            mask[offset : offset + 6] = False
        elif rotary:
            targets = column(target_key)
            action[:, offset : offset + 3] = targets[:, :3] - parent_pose[:3]
            rotation = Rotation.from_rotvec(targets[:, 3:]) * Rotation.from_rotvec(parent_pose[3:]).inv()
            action[:, offset + 3 : offset + 6] = rotation.as_rotvec()
        else:
            reference_pose = column(f"{component}_state_base_cart_pos")[0] if explicit_frames else parent_pose
            reference = _matrices(reference_pose)
            targets = _matrices(column(target_key))
            if not explicit_frames and component != "torso":
                # Legacy recordings store arm poses relative to the torso. Convert through
                # xyz + rotvec just as the base-frame columns in the training schema did.
                reference = _matrices(_poses(_matrices(column("torso_state_cart_pos")[:1]) @ reference))
                targets = _matrices(_poses(_matrices(column("torso_cmd_cart_pos")) @ targets))
            reference = reference[0]
            inverse = np.eye(4)
            inverse[:3, :3] = reference[:3, :3].T
            inverse[:3, 3] = -inverse[:3, :3] @ reference[:3, 3]
            action[:, offset : offset + 6] = _poses(inverse @ targets)
        if component != "torso":
            gripper = offset + 6
            state_key = f"{component}_gripper_state_pos"
            action_key = f"{component}_gripper_cmd_pos"
            if state_key in table.column_names:
                state[gripper] = column(state_key)[0, 0]
            if action_key in table.column_names:
                action[:, gripper] = column(action_key)[:, 0]
            else:
                mask[gripper] = False
    return torch.from_numpy(state), torch.from_numpy(action), torch.from_numpy(mask.copy())


@lru_cache(maxsize=2)
def _motor_table(path, columns):
    return pq.ParquetFile(path).read(columns=list(columns), use_threads=False)


class _Moz1Episodes(EpisodeDataset):
    def __init__(
        self, root, repo_id, source_index, config, *, augment, posttrain_transform, embodiment, normalizers
    ):
        self.root = Path(root)
        self.repo_id = repo_id
        self.source_index = source_index
        self.config = config
        self.embodiment = embodiment
        self.normalizers = normalizers
        self.info = json.loads((self.root / "meta/info.json").read_text())
        if self.info.get("codebase_version") != "v2.1" or (config.state_dim, config.action_dim) != (20, 20):
            raise ValueError("Weighted Moz1 recordings require LeRobot v2.1 and 20-dimensional state/action")
        features = self.info["features"]
        self.cameras = {key: key.removeprefix("observation.images.") for key in config.image_sizes}
        for src in self.cameras.values():
            if features.get(src, {}).get("dtype") not in ("video", "image"):
                raise ValueError(f"{self.root}: missing camera {src}")
        self.motor_fields = [
            k for k in features if k.endswith(("_cart_pos", "_gripper_cmd_pos", "_gripper_state_pos"))
        ]
        observation = config.observation_config
        self.rotary_actions = observation.get("delta_space") == "rotary"
        self.cam_high_roi = _cam_high_roi(observation)
        self.pitch_key = None
        if self.cam_high_roi is not None:
            cv2.setNumThreads(1)
            if "pitchfix" in self.info:
                self.pitch_key = observation.get(
                    "cam_high_pitch_metadata_key", "headset_first_frame_pitch_rad"
                )
                self.target_pitch = np.deg2rad(observation.get("cam_high_pitch_target_deg", 0.0))
                if self.pitch_key in features:
                    self.motor_fields.append(self.pitch_key)
        self.tasks = {int(r["task_index"]): r["task"] for r in self._jsonl("meta/tasks.jsonl")}
        labels = {i: self._task(i).lower() for i in self.tasks}
        accepted = [i for i, name in labels.items() if not any(s in name for s in _UNKNOWN_LABELS)]
        self.episodes = sorted(self._jsonl("meta/episodes.jsonl"), key=lambda r: r["episode_index"])
        if not self.episodes or self.info["fps"] <= 0:
            raise ValueError(f"Missing episodes or invalid FPS in {root}")
        self.valid = []
        self.boundaries = []
        for ep in self.episodes:
            path = self._path(self.info["data_path"], ep["episode_index"])
            headers = pq.ParquetFile(path).read(
                columns=["timestamp", "episode_index", "task_index"], use_threads=False
            )
            tasks = headers["task_index"].to_numpy()
            if len(tasks) != int(ep["length"]) or not np.all(
                headers["episode_index"].to_numpy() == ep["episode_index"]
            ):
                raise ValueError(f"Episode metadata does not match {path}")
            if not np.all(np.abs(np.diff(headers["timestamp"].to_numpy()) - 1 / self.info["fps"]) <= 1e-4):
                raise ValueError(f"Inconsistent frame timestamps in {path}")
            self.valid.append(np.flatnonzero(np.isin(tasks, accepted)))
            self.boundaries.append(np.r_[np.flatnonzero(tasks[1:] != tasks[:-1]) + 1, len(tasks)])
        self.ends = np.cumsum([len(frames) for frames in self.valid]).tolist()
        self.augmentation = (
            ImageTransforms(ImageTransformsConfig(use_posttrain_transform=posttrain_transform))
            if augment
            else None
        )

    def _task(self, index):
        texts = self.tasks[index]
        if isinstance(texts, str):
            return texts
        if not texts:
            return "unknown"
        if len(texts) == 1:
            return texts[0]
        return random.choices(texts, weights=[0.6] + [0.4 / (len(texts) - 1)] * (len(texts) - 1))[0]

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        slot = bisect.bisect_right(self.ends, index)
        frame = int(self.valid[slot][index - (self.ends[slot - 1] if slot else 0)])
        bounds = self.boundaries[slot]
        return (
            self.episodes[slot]["episode_index"],
            frame,
            int(bounds[bounds.searchsorted(frame, side="right")]),
        )

    def motor_sample(self, index):
        episode, frame, end = self.locate(index)
        path = self._path(self.info["data_path"], episode)
        table = _motor_table(path, ("timestamp", "task_index", *self.motor_fields))
        count = min(self.config.horizon, end - frame)
        state, actions, mask = _motor_chunk(table.slice(frame, count), rotary=self.rotary_actions)
        indices = torch.arange(self.config.horizon)
        row = {
            "timestamp": table["timestamp"][frame].as_py(),
            "task_index": table["task_index"][frame].as_py(),
        }
        if self.pitch_key in table.column_names:
            row[self.pitch_key] = table[self.pitch_key][frame].as_py()
        return row, {
            "observation.state": state,
            "action": actions[indices.clamp(max=count - 1)],
            "action_mask": mask.expand(self.config.horizon, -1),
            "action_is_pad": indices >= count,
        }

    def __getitem__(self, index):
        episode, frame, _ = self.locate(index)
        row, sample = self.motor_sample(index)
        sample["observation.state"] = self.normalizers[0](sample["observation.state"])
        sample["action"] = self.normalizers[1](sample["action"])
        if self.config.action_clip is not None:
            sample["action"].clamp_(-self.config.action_clip, self.config.action_clip)
        sample.update(
            norm_per_task=True,
            dagger_type=int(self.info.get("dagger_type") == "teleop"),
            dataset_name=self.repo_id,
            dataset_index=self.source_index,
            embodiment=self.embodiment,
            sample_type="rb",
            action_unnorm_min=self.normalizers[1].min,
            action_unnorm_max=self.normalizers[1].max,
        )
        for key, src in self.cameras.items():
            if self.info["features"][src]["dtype"] == "image":
                row[src] = self._rows(episode)[frame][src]
            image = self._image(episode, row, src, tolerance=1e-4)
            size = self.config.image_sizes[key]
            if src == "cam_high" and self.cam_high_roi is not None:
                pitch_delta = None
                if self.pitch_key is not None:
                    pitch = np.asarray(row.get(self.pitch_key, self.target_pitch)).item()
                    pitch_delta = float(pitch) - self.target_pitch
                    if not math.isfinite(pitch_delta):
                        raise ValueError(f"Invalid {self.pitch_key} in episode {episode}, frame {frame}")
                grid = _cam_high_map(image.shape[:2], tuple(size), self.cam_high_roi, pitch_delta)
                image = cv2.remap(image, grid, None, cv2.INTER_LINEAR)
            image = resize_image(image, size)
            sample[key] = self.augmentation(image, cam_key=key) if self.augmentation else image
        task = self._task(row["task_index"])
        parts = task.split("|||")
        sample["task"] = parts[1].strip() if len(parts) == 2 else task
        return sample


class _RankBatches(Sampler):
    def __init__(self, sizes, weights, batch_size, rank, world_size):
        mass = np.repeat(weights, sizes).astype(np.float64)
        if not len(mass) or not np.isfinite(mass).all() or np.any(mass < 0) or mass.sum() <= 0:
            raise ValueError(
                "The selected frames must have finite, nonnegative weights and positive total mass"
            )
        self.probability = mass / mass.sum()
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size

    def __len__(self):
        return math.ceil(len(self.probability) / (self.batch_size * self.world_size))

    def __iter__(self):
        frames = np.random.choice(len(self.probability), size=len(self.probability), p=self.probability)
        for step in range(len(self)):
            first = (step * self.world_size + self.rank) * self.batch_size
            yield frames[np.arange(first, first + self.batch_size) % len(frames)].tolist()


def _collate(samples, *, config, tokenizer, image_processor):
    batch = default_collate(samples)
    batch["norm_per_task"] = True
    batch["prefix"] = prepare_batch(batch, batch["observation.state"], config, tokenizer, image_processor)
    return batch


def make_weighted_loader(
    root,
    manifest,
    model_config,
    *,
    stats,
    batch_size,
    rank,
    world_size,
    workers,
    augment,
    posttrain_transform,
    embodiment="",
    generator=None,
    tokenizer,
    image_processor,
):
    """Draw contiguous per-rank batches from the same weighted Moz1 frame stream on every rank."""
    weights = manifest if isinstance(manifest, dict) else json.loads(Path(manifest).read_text())
    if not isinstance(weights, dict) or not weights:
        raise ValueError("Expected a nonempty JSON object mapping dataset paths to frame weights")
    if isinstance(stats, (str, Path)):
        stats = json.loads(Path(stats).read_text())
    if not stats:
        raise ValueError("Weighted Moz1 training requires observation.state and action min/max statistics")
    normalizers = MinMax(20, stats["observation.state"]), MinMax(20, stats["action"])
    sources = [
        _Moz1Episodes(
            Path(root) / name,
            name,
            index,
            model_config,
            augment=augment,
            posttrain_transform=posttrain_transform,
            embodiment=embodiment,
            normalizers=normalizers,
        )
        for index, name in enumerate(weights)
    ]
    sampler = _RankBatches(
        [len(source) for source in sources], list(weights.values()), batch_size, rank, world_size
    )
    collate_fn = partial(_collate, config=model_config, tokenizer=tokenizer, image_processor=image_processor)
    return DataLoader(
        ConcatDataset(sources),
        batch_sampler=sampler,
        num_workers=workers,
        generator=generator,
        persistent_workers=workers > 0,
        pin_memory=True,
        collate_fn=collate_fn,
    )
