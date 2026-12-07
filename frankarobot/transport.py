# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

"""WebSocket transport with msgpack serialization for NumPy arrays."""

import msgpack
import numpy as np


def _encode(value):
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("Object arrays cannot be sent")
        return {
            b"__ndarray__": True,
            b"data": value.tobytes(),
            b"dtype": value.dtype.str,
            b"shape": value.shape,
        }
    if isinstance(value, np.generic):
        return {b"__npgeneric__": True, b"data": value.item(), b"dtype": value.dtype.str}
    raise TypeError(f"Unsupported message value: {type(value)}")


def _decode(value):
    if b"__ndarray__" in value:
        dtype = np.dtype(value[b"dtype"])
        if dtype.hasobject:
            raise ValueError("Object arrays cannot be received")
        return np.frombuffer(value[b"data"], dtype=dtype).reshape(value[b"shape"]).copy()
    if b"__npgeneric__" in value:
        return np.dtype(value[b"dtype"]).type(value[b"data"])
    return value


def pack(value):
    return msgpack.packb(value, default=_encode, use_bin_type=True)


def unpack(value):
    if not isinstance(value, bytes):
        raise RuntimeError(f"Server returned an error: {value}")
    return msgpack.unpackb(value, object_hook=_decode, raw=False, strict_map_key=False)


class PolicyClient:
    def __init__(self, host="localhost", port=5678):
        # DROID's Python 3.7 environment uses websockets 11 without keepalive options.
        import inspect

        from websockets.sync.client import connect

        keepalive = (
            {"ping_interval": 60, "ping_timeout": 120}
            if "ping_interval" in inspect.signature(connect).parameters
            else {}
        )
        self.connection = connect(f"ws://{host}:{port}", compression=None, max_size=None, **keepalive)
        self.metadata = unpack(self.connection.recv(timeout=120))

    def infer(self, observation):
        self.connection.send(pack(observation))
        response = unpack(self.connection.recv(timeout=120))
        actions = np.asarray(response["actions"], dtype=np.float64)
        if (
            actions.ndim != 2
            or actions.shape[1] != 7
            or not 1 <= len(actions) <= 16
            or not np.isfinite(actions).all()
        ):
            raise ValueError("Expected finite Franka actions with shape [1..16,7]")
        return actions

    def close(self):
        self.connection.close()
