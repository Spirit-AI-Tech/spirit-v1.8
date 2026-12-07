# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

"""Local LeRobot v2.1 episodes: image/state/task -> padded action chunk.

State and action columns contain numeric vectors.
"""

import bisect
import io
import json
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset

from model.processing import resize_image

from .transforms import ImageTransforms, ImageTransformsConfig


def relative_pose_chunk(actions, state, starts):
    """For each xyz+rotvec block, express targets relative to the current pose.

    T_delta[k] = inverse(T_state[t]) @ T_action[t+k]. All targets in a chunk
    use the same observation reference; gripper/unlisted dimensions stay absolute.
    """
    from scipy.spatial.transform import Rotation

    result = actions.copy()
    for start in starts:
        ref_rot = Rotation.from_rotvec(state[start + 3 : start + 6])
        result[:, start : start + 3] = ref_rot.inv().apply(
            actions[:, start : start + 3] - state[start : start + 3]
        )
        result[:, start + 3 : start + 6] = (
            ref_rot.inv() * Rotation.from_rotvec(actions[:, start + 3 : start + 6])
        ).as_rotvec()
    return result


@lru_cache(maxsize=2)
def _episode_rows(path):
    return pq.read_table(path).to_pylist()


class EpisodeDataset(Dataset):
    def __init__(
        self,
        root,
        config,
        *,
        embodiment="",
        augment=True,
        posttrain_transform=True,
        relative_pose_starts=None,
    ):
        self.root = Path(root)
        self.config = config
        self.embodiment = embodiment
        self.relative_pose_starts = list(
            config.relative_pose_starts if relative_pose_starts is None else relative_pose_starts
        )
        self.info = json.loads((self.root / "meta/info.json").read_text())
        if self.info.get("codebase_version") != "v2.1":
            raise ValueError("This reader accepts local LeRobot v2.1 datasets")
        for key, dim in (("observation.state", config.state_dim), ("action", config.action_dim)):
            feature = self.info["features"].get(key, {})
            if feature.get("shape") != [dim]:
                raise ValueError(f"Dataset must supply {key} as a numeric [{dim}] vector")
        for key in config.image_sizes:
            if self.info["features"].get(key, {}).get("dtype") not in ("image", "video"):
                raise ValueError(f"Missing image/video camera feature: {key}")
        if any(s < 0 or s + 6 > min(config.state_dim, config.action_dim) for s in self.relative_pose_starts):
            raise ValueError("Each relative pose block must fit six dimensions in both state and action")
        if len({i for s in self.relative_pose_starts for i in range(s, s + 6)}) != 6 * len(
            self.relative_pose_starts
        ):
            raise ValueError("Relative pose blocks must not overlap")
        self.tasks = {int(row["task_index"]): row["task"] for row in self._jsonl("meta/tasks.jsonl")}
        self.episodes = sorted(self._jsonl("meta/episodes.jsonl"), key=lambda x: x["episode_index"])
        self.ends = np.cumsum([int(ep["length"]) for ep in self.episodes]).tolist()
        if not self.ends or any(ep["length"] <= 0 for ep in self.episodes):
            raise ValueError("Dataset must contain nonempty episodes")
        self.augmentation = (
            ImageTransforms(ImageTransformsConfig(use_posttrain_transform=posttrain_transform))
            if augment
            else None
        )

    def _jsonl(self, name):
        return [json.loads(line) for line in (self.root / name).read_text().splitlines() if line.strip()]

    def _path(self, template, episode, **extra):
        return self.root / template.format(
            episode_index=episode, episode_chunk=episode // self.info.get("chunks_size", 1000), **extra
        )

    def _rows(self, episode):
        path = self._path(self.info["data_path"], episode)
        return _episode_rows(path.resolve())

    def __len__(self):
        return self.ends[-1]

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        slot = bisect.bisect_right(self.ends, index)
        frame = index - (self.ends[slot - 1] if slot else 0)
        episode = self.episodes[slot]
        return episode["episode_index"], frame, episode["length"]

    def motor_sample(self, index):
        episode, frame, length = self.locate(index)
        rows = self._rows(episode)
        if len(rows) != length:
            raise ValueError(f"Episode {episode}: metadata length does not match parquet")
        row = rows[frame]
        # Stop at a task change as well as the episode boundary.
        end = frame + 1
        while end < min(length, frame + self.config.horizon) and rows[end]["task_index"] == row["task_index"]:
            end += 1
        indices = np.minimum(np.arange(frame, frame + self.config.horizon), end - 1)
        state = np.asarray(row["observation.state"], dtype=np.float32)
        actions = np.asarray([rows[i]["action"] for i in indices], dtype=np.float32)
        if self.relative_pose_starts:
            actions = relative_pose_chunk(actions, state, self.relative_pose_starts)
        if not np.isfinite(state).all() or not np.isfinite(actions).all():
            raise ValueError(f"Non-finite motor values in episode {episode}, frame {frame}")
        mask = np.asarray(
            [rows[i].get("action_mask", [True] * self.config.action_dim) for i in indices], dtype=bool
        )
        return row, {
            "observation.state": torch.from_numpy(state),
            "action": torch.from_numpy(actions),
            "action_mask": torch.from_numpy(mask),
            "action_is_pad": torch.from_numpy(np.arange(frame, frame + self.config.horizon) >= end),
        }

    def _image(self, episode, row, key, *, tolerance=None):
        if self.info["features"][key]["dtype"] == "video":
            path = self._path(self.info["video_path"], episode, video_key=key)
            target = float(row["timestamp"])
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                start = target if tolerance is None else max(0.0, target - tolerance)
                container.seek(int(start / stream.time_base), stream=stream, backward=True)
                nearest, distance = None, float("inf")
                for frame in container.decode(stream):
                    if frame.time is None:
                        continue
                    error = abs(frame.time - target)
                    if error < distance:
                        nearest, distance = frame.to_ndarray(format="rgb24"), error
                    if (tolerance is not None and error < tolerance) or frame.time >= target:
                        break
            limit = 1.5 / self.info["fps"] if tolerance is None else tolerance
            if nearest is None or distance > limit:
                raise ValueError(f"Missing video frame near {target}s: {path}")
            return nearest
        value = row[key]
        if isinstance(value, dict):
            source = (
                io.BytesIO(value["bytes"]) if value.get("bytes") is not None else self.root / value["path"]
            )
        else:
            source = self.root / value
        with Image.open(source) as image:
            return np.array(image.convert("RGB"))

    def __getitem__(self, index):
        episode, _, _ = self.locate(index)
        row, sample = self.motor_sample(index)
        for key, size in self.config.image_sizes.items():
            image = resize_image(self._image(episode, row, key), size)
            sample[key] = self.augmentation(image, cam_key=key) if self.augmentation else image
        task = self.tasks[int(row["task_index"])]
        # Public datasets should store the actual instruction, without internal task tags.
        sample.update(task=task, embodiment=self.embodiment)
        return sample

    def statistics(self, sample_count=10000, seed=42):
        """1st/99th percentiles, after chunk-relative conversion and before normalization."""
        if sample_count < 1:
            raise ValueError("sample_count must be positive")
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(self), min(sample_count, len(self)), replace=False)
        states, actions = [], []
        for index in indices:
            _, sample = self.motor_sample(int(index))
            states.append(sample["observation.state"].numpy()[None])
            value = sample["action"].numpy().copy()
            mask = sample["action_mask"].numpy() & ~sample["action_is_pad"].numpy()[:, None]
            actions.append(np.where(mask, value, np.nan))
        result = {}
        for key, values in (("observation.state", states), ("action", actions)):
            limits = np.nanpercentile(np.concatenate(values), [1, 99], axis=0)
            if not np.isfinite(limits).all():
                raise ValueError(f"No valid statistics for one or more dimensions of {key}")
            result[key] = {"min": limits[0].tolist(), "max": limits[1].tolist()}
        return result
