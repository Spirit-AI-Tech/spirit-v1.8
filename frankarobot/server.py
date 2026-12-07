# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

"""Serve Franka inference over binary WebSocket messages."""

import argparse
import logging
import threading
import time

from websockets.exceptions import ConnectionClosed

from .transport import pack, unpack


def make_handler(infer, metadata):
    lock = threading.Lock()

    def handler(connection):
        connection.send(pack(metadata))
        for message in connection:
            try:
                observation = unpack(message)
                start = time.perf_counter()
                with lock:
                    actions = infer(observation)
                connection.send(
                    pack(
                        {
                            "actions": actions,
                            "server_timing": {"infer_ms": (time.perf_counter() - start) * 1000},
                        }
                    )
                )
            except ConnectionClosed:
                return  # A client may quit while inference is still running.
            except Exception:
                logging.exception("Franka inference request failed")
                connection.send("Inference failed; check the server log")
                connection.close(code=1011, reason="Inference failed")
                return

    return handler


def main():
    from websockets.sync.server import serve

    from inference import SpiritExecutor

    from .processing import FrankaProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5678)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--used-chunk-size", type=int, default=16)
    parser.add_argument("--gripper-threshold", type=float, default=0.5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    processor = FrankaProcessor.from_checkpoint(args.checkpoint, gripper_threshold=args.gripper_threshold)
    executor = SpiritExecutor(args.checkpoint, args.device)
    if not 1 <= args.used_chunk_size <= executor.policy.config.horizon:
        raise ValueError("used-chunk-size must fit the checkpoint horizon")

    def infer(observation):
        task = observation.get("task")
        if not isinstance(task, str) or not task.strip():
            raise ValueError("Provide a nonempty task string")
        batch = processor.preprocess(observation)
        actions = executor.infer(batch, task, embodiment="franka single arm")
        return processor.postprocess(actions, batch["observation.state"])[: args.used_chunk_size]

    with serve(
        make_handler(infer, args.checkpoint),
        args.host,
        args.port,
        compression=None,
        max_size=32 * 1024 * 1024,
        ping_interval=60,
        ping_timeout=120,
    ) as server:
        logging.info("Franka chunk server listening on %s:%s", args.host, args.port)
        server.serve_forever()


if __name__ == "__main__":
    main()
