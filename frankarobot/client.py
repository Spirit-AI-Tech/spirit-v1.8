# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

"""Franka chunk client: DROID hardware, or an offline NPZ observation replay."""

import argparse
import os
import select
import sys
import time

import numpy as np

from . import IMAGE_KEYS
from .transport import PolicyClient


def extract_observation(observation, camera_ids, external_camera, task):
    images = {}
    for name, serial in camera_ids.items():
        matches = [image for key, image in observation["image"].items() if serial in key and "left" in key]
        if len(matches) != 1:
            raise ValueError(f"Expected one left stereo image for {name} camera {serial}")
        images[name] = np.ascontiguousarray(matches[0][..., :3][..., ::-1])
    other = "left" if external_camera == "right" else "right"
    robot = observation["robot_state"]
    state = np.concatenate((np.asarray(robot["cartesian_position"])[:6], [robot["gripper_position"]]))
    return {
        IMAGE_KEYS[0]: images[external_camera],
        IMAGE_KEYS[1]: images["wrist"],
        IMAGE_KEYS[2]: images[other],
        "observation.state": state.astype(np.float32),
        "task": task,
    }


def run_robot(args, client):
    import termios
    import tty

    from droid.robot_env import RobotEnv

    if not sys.stdin.isatty():
        raise ValueError("Hardware mode needs an interactive terminal")
    camera_ids = {"left": args.left_camera_id, "right": args.right_camera_id, "wrist": args.wrist_camera_id}
    if any(not value for value in camera_ids.values()) or len(set(camera_ids.values())) != 3:
        raise ValueError("Provide three distinct camera serials")
    homes = []
    for item in args.homes:
        name, values = item.split(":", 1)
        joints = np.deg2rad(np.asarray([float(x) for x in values.split(",")]))
        if joints.shape != (7,) or not np.isfinite(joints).all():
            raise ValueError("Each home requires seven finite joint angles in degrees")
        homes.append((name, joints))
    # Reset DROID, then move to the selected home.
    env = RobotEnv(
        action_space="cartesian_position", gripper_action_space="position", do_reset=args.home_on_start
    )
    prompt_index = home_index = 0
    chunk = iter(())
    paused = force_infer = True
    fd = sys.stdin.fileno()
    previous = termios.tcgetattr(fd)
    try:
        if args.home_on_start:
            env._robot.update_joints(homes[0][1], velocity=False, blocking=True)
        print("Paused. Space: start/pause; R: home; 1–9: task; Z/X/C/V: select home; Q: quit.")
        tty.setcbreak(fd)
        while True:
            start = time.time()
            data = os.read(fd, 64) if select.select([fd], [], [], 0)[0] else b""
            key = chr(data[0]).lower() if data else None
            if key == "q":
                break
            if key == "r":
                env._robot.update_joints(homes[home_index][1], velocity=False, blocking=True)
                chunk = iter(())
                paused = force_infer = True
                continue
            if key == " ":
                paused = not paused
                # Preserve the remaining action chunk when pausing.
                print("Paused" if paused else args.prompts[prompt_index])
            if key and key in "123456789":
                index = int(key) - 1
                if index < len(args.prompts) and index != prompt_index:
                    prompt_index = index
                    chunk = iter(())
                    paused = force_infer = True
                    env._robot.update_joints(homes[home_index][1], velocity=False, blocking=True)
                    print("Task:", args.prompts[prompt_index])
            if key and key in "zxcv" and "zxcv".index(key) < len(homes):
                home_index = "zxcv".index(key)
                print("Selected home:", homes[home_index][0])
            if paused:
                time.sleep(0.1)
                continue

            # Keep camera/state reads at every action, even while consuming a chunk.
            observation = extract_observation(
                env.get_observation(), camera_ids, args.external_camera, args.prompts[prompt_index]
            )
            action = next(chunk, None)
            if action is None:
                observation["force_infer"] = force_infer
                chunk = iter(np.asarray(client.infer(observation), dtype=np.float32))
                force_infer = False
                action = next(chunk)
            print("Action: [" + " ".join(f"{value:.4f}" for value in action) + "]")
            env.step(action)
            # Include observation reads and inference in the control-period budget.
            remaining = 1 / args.control_freq - (time.time() - start)
            if remaining > 0:
                time.sleep(remaining)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, previous)
        if hasattr(env, "close"):
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=5678)
    parser.add_argument("--replay", help="NPZ with three RGB uint8 images and observation.state; no hardware")
    parser.add_argument("--output", default="franka_actions.npy")
    parser.add_argument("--prompts", nargs="+", default=["Pick up the bowl."])
    parser.add_argument("--homes", nargs="+", default=["home:1,-40,0,-146,-1,108,2"])
    parser.add_argument(
        "--home-on-start",
        action="store_true",
        help="Reset DROID (including gripper), then move to the first home before waiting for Space",
    )
    parser.add_argument("--left-camera-id")
    parser.add_argument("--right-camera-id")
    parser.add_argument("--wrist-camera-id")
    parser.add_argument("--external-camera", choices=["left", "right"], default="right")
    parser.add_argument("--control-freq", type=float, default=15)
    args = parser.parse_args()
    if not np.isfinite(args.control_freq) or args.control_freq <= 0:
        parser.error("--control-freq must be finite and positive")
    client = PolicyClient(args.host, args.port)
    try:
        if args.replay:
            with np.load(args.replay, allow_pickle=False) as data:
                observation = {key: data[key] for key in (*IMAGE_KEYS, "observation.state")}
                observation["task"] = str(data["task"].item()) if "task" in data else args.prompts[0]
            actions = client.infer(observation)
            np.save(args.output, actions)
            print(f"Saved {actions.shape} actions to {args.output}; no robot connected")
        else:
            run_robot(args, client)
    finally:
        client.close()


if __name__ == "__main__":
    main()
