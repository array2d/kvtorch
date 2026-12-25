"""Small, immutable control records for one trusted job. No training process group."""
import json
import math
from datetime import timedelta

from torch.distributed import TCPStore


def _validate(value):
    if type(value) is dict and value:
        for key, item in value.items():
            if type(key) is not str or not key or "/" in key:
                raise ValueError("control keys must be nonempty path segments")
            _validate(item)
    elif type(value) is list and value:
        for item in value:
            _validate(item)
    elif type(value) in (str, bool):
        return
    elif type(value) is int and -(2**63) <= value < 2**63:
        return
    elif type(value) is float and math.isfinite(value):
        return
    else:
        raise TypeError("control records accept only scalar configuration and nonempty maps/lists")


def encode(record):
    _validate(record)
    data = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    if len(data) > 16384:
        raise ValueError("control record exceeds 16 KiB")
    return data


class Control:
    """Each key has one meaning within an attempt. Identical retries are safe."""

    def __init__(self, host, port, job, *, server=False, timeout=120):
        if not job or "/" in job:
            raise ValueError("job must be one path segment")
        self.prefix = job + "/"
        self.store = TCPStore(host, port, None, server, timedelta(seconds=timeout),
                              wait_for_workers=False)

    def publish(self, key, record):
        data = encode(record)
        if self.store.compare_set(self.prefix + key, b"", data) != data:
            raise ValueError(f"conflicting control record {key}")

    def read(self, key):
        data = self.store.get(self.prefix + key)
        if len(data) > 16384:
            raise ValueError("oversized control record")
        value = json.loads(data)
        _validate(value)
        return value

    def require_all(self, prefix, pods, record):
        keys = [f"{prefix}/{pod}" for pod in range(pods)]
        self.store.wait([self.prefix + key for key in keys])
        for pod, key in enumerate(keys):
            if encode(self.read(key)) != encode(dict(record, pod=pod)):
                raise ValueError(f"unexpected receipt from pod {pod}")
