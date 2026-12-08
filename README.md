# Spirit v1.8

The official PyTorch implementation of **Spirit v1.8**, a vision-language-action
model for robotic manipulation. This repository provides model checkpoints,
inference interfaces, a Franka robot example, and fine-tuning code.

<!-- Tech Report URL: -->

## Directory Structure

```text
spirit-v1.8/
├── model/                           # Spirit policy and preprocessing
│   ├── modeling_spirit.py           # MoT policy, loss, and action sampling
│   ├── processing.py                # Camera, state, and prompt preprocessing
│   └── packed_training.py           # Packed attention for training
│
├── inference/                       # Local PyTorch inference
│   ├── executor.py                  # Run one observation through the policy
│   ├── run.py                       # Inference CLI
│   └── run.sh                       # Inference launcher
│
├── frankarobot/                     # Optional Franka integration
│   ├── processing.py                # Franka observation and action adapters
│   ├── server.py                    # WebSocket inference service
│   ├── client.py                    # DROID execution and offline replay
│   ├── transport.py                 # Shared binary transport
│   ├── run_franka_server.sh          # Launch the Franka server
│   └── run_franka_client.sh          # Launch the Franka client
│
├── training/                        # Fine-tuning pipeline
│   ├── dataset.py                   # Episode loading and action chunks
│   ├── weighted_dataset.py          # Weighted sampling and pose conversion
│   ├── distributed.py               # Sharding, optimization, and checkpointing
│   ├── transforms.py                # Training image augmentation
│   ├── train.py                     # Fine-tuning loop
│   ├── train.sh                     # Training launcher
│   ├── config.py                    # Recipe parsing and CLI overrides
│   └── config/                      # Fine-tuning recipes
│       ├── spirit-v1.8-franka.json  # Recipe for Spirit-v1.8-Franka
│       └── spirit-v1.8-moz1.json    # Recipe for Spirit-v1.8-Moz1
│
├── pyproject.toml                   # Package and dependency settings
└── README.md
```

## Installation & Setup

1. From the repository root, create a virtual environment with Python 3.10 or later.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   ```

2. For FSDP2 or inference with FlashAttention 2, install CUDA-enabled PyTorch
   and torchvision first. Then run the commands below.

   ```bash
   python -m pip install packaging setuptools wheel ninja
   python -m pip install flash-attn==2.8.3 --no-build-isolation
   ```

   Choose the installation command for your workflow.

   ```bash
   python -m pip install -e .                                     # Local inference
   python -m pip install --only-binary=av -e '.[training,fsdp2]'  # CUDA fine-tuning with FSDP2
   python -m pip install --only-binary=av -e '.[training]'        # Fine-tuning with DDP
   python -m pip install -e '.[franka]'                           # Franka adapter dependencies
   ```

## Model Checkpoints

| Checkpoint         | Type             | Local directory                     | Hugging Face |
| ------------------ | ---------------- | ----------------------------------- | ------------ |
| Spirit-v1.8-Moz1   | Base Model       | `checkpoints/Spirit-v1.8-Moz1/`   | [Download](https://huggingface.co/Spirit-AI-robotics/Spirit-v1.8-Moz1) |
| Spirit-v1.8-Franka | Fine-tuned Model | `checkpoints/Spirit-v1.8-Franka/` | [Download](https://huggingface.co/Spirit-AI-robotics/Spirit-v1.8-Franka) |

Before training, place the complete checkpoint in the local directory listed
above. If you store it elsewhere, set `checkpoint` in the recipe's `training`
section to that directory.

Each checkpoint contains its weights, model configuration and preprocessing assets:

```text
checkpoints/Spirit-v1.8-Franka/
├── config.json
├── model.safetensors
└── assets/                     # Model structure, tokenizer and image processor files
```

Pass the complete checkpoint directory to `--checkpoint` or
`SpiritExecutor(checkpoint)`. Fine-tuning saves the same format.

## Run on Franka

Use **Spirit-v1.8-Franka**. The server runs model inference on a GPU; the client
reads camera images and robot state and sends actions through DROID's `RobotEnv`.
They can run on the same machine or on separate machines.

### 1. Start the Server

In the GPU environment configured above:

```bash
bash frankarobot/run_franka_server.sh \
  --checkpoint checkpoints/Spirit-v1.8-Franka \
  --host 0.0.0.0 \
  --port 5678
```

### 2. Start the Client

Use the robot's configured DROID environment, with `droid.robot_env.RobotEnv`,
`numpy`, `msgpack>=1,<2` and `websockets>=11,<16` installed. Start the robot
controller and cameras, then run from this repository:

```bash
bash frankarobot/run_franka_client.sh \
  --host GPU_SERVER_IP \
  --port 5678 \
  --left-camera-id LEFT_SERIAL \
  --right-camera-id RIGHT_SERIAL \
  --wrist-camera-id WRIST_SERIAL \
  --external-camera right \
  --control-freq 15 \
  --prompts "pick up the bottle" "open the top drawer" \
  --homes 'home:1,-40,0,-146,-1,108,2'
```

Replace the server address, camera serial numbers and home joint angles with
your setup. Home angles are in degrees. Use `127.0.0.1` when the client and
server share the same host network.

The client starts paused. Press **Space** to start or pause, **1–9** to switch
to a different task and return home, **R** to return home, and **Q** to quit.
Task switching pauses execution. The current pose is preserved on startup;
add `--home-on-start` to reset the robot and move to the configured home.

The generic model interface is
`SpiritExecutor.infer(observation, task, embodiment=...)` in `inference/executor.py`
(or `DuoRTSpiritExecutor` / `--backend duort [--fast-precision {bf16,fp8}] [--async-slow]`
when [DuoRT](https://github.com/duort-project/duort) is installed).

## Finetune Guide

Training data is not included with this repository. Before running either
recipe, set `data.dataset` to the local directory of a compatible LeRobot v2.1
dataset. You can use a downloaded public dataset.

From the repository root, run the command for your starting checkpoint.

```bash
bash training/train.sh --config training/config/spirit-v1.8-moz1.json
bash training/train.sh --config training/config/spirit-v1.8-franka.json
```

### Customize a recipe

- Both recipes use `data.sample_weights_cfg` for Moz1 recordings with separate
  arm and torso columns. For standard LeRobot v2.1 datasets, remove it and set
  `data.embodiment` for your robot. Match the checkpoint's state and action
  dimensions, action convention, and camera keys.
- Use `training.deterministic` for repeatable training results under the same conditions.

## License

Code is released by Spirit AI Team under the [MIT License](LICENSE).
Qwen3-VL, Transformers and Diffusers have their own licenses. Model weights and
datasets are subject to the terms of their respective releases.
