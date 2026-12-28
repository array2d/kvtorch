"""Immutable configuration trees with native typed keys and XValue leaves."""

from kvlangxvalue import LANGTYPE, Store
import torch

from .keys import map_key, segment
from .kvspace import inline_value
from .kvtorch import _host_tensor, write_tensor


def write_config(space, root, value):
    """Store nonempty maps/lists and independent typed leaves during initialization."""
    if not space.initializing or not root.endswith("/"):
        raise ValueError("configuration requires a new space and a directory path")
    if isinstance(value, dict) and value:
        entries = ((segment(k), v) for k, v in value.items())
    elif isinstance(value, list) and value:
        entries = ((f"@uint32:{i}", v) for i, v in enumerate(value))
    else:
        raise ValueError("configuration containers must be nonempty dicts or lists")
    store = Store(space)
    for key, item in entries:
        path = root + key
        if isinstance(item, (list, dict)):
            write_config(space, path + "/", item)
        elif isinstance(item, torch.Tensor):
            if not item.ndim or not item.numel() or item.layout != torch.strided or item.is_quantized:
                raise ValueError(path)
            write_tensor(space, path, item)
        else:
            store.write(path, item)


def read_config(space, root):
    """Reconstruct a configuration without importing its producer's model or schema."""
    members = space.list(root)
    if not members:
        raise ValueError(root)
    sequence = members[0].startswith("@uint32:")
    store = Store(space)
    result = {}
    for member in members:
        token = member.removesuffix("/")
        if sequence != token.startswith("@uint32:"):
            raise ValueError(f"mixed sequence and map keys at {root}")
        key = int(token[8:]) if sequence else map_key(token)
        if key in result:
            raise ValueError(f"keys collide in Python at {root}{token}")
        path = root + member
        if member.endswith("/"):
            result[key] = read_config(space, path)
        else:
            value = inline_value(space, path)
            kind = value.get_attr(LANGTYPE)
            if kind.startswith(b"[") and not kind.startswith(b"[]"):
                result[key] = _host_tensor(value.body, kind).clone()
            else:
                result[key] = store.read(path, kind.decode())
    if not sequence:
        return result
    if result.keys() != set(range(len(result))):
        raise ValueError(f"non-contiguous sequence at {root}")
    return [result[i] for i in range(len(result))]
