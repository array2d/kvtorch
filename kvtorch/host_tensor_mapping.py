import ctypes
import math
import mmap

import kvspace
import torch

from kvtorch.shared_space import pin


def encode_langtype(shape, dtype):
    dimensions = "[" + ",".join(map(str, shape)) + "]" if shape else ""
    return (dimensions + str(dtype).removeprefix("torch.")).encode()


def decode_langtype(text):
    dimensions, _, datatype = text.rpartition("]")
    shape = tuple(map(int, dimensions[1:].split(","))) if dimensions else ()
    return shape, getattr(torch, datatype)


def value_offset(space, path):
    offset = ctypes.c_uint64()
    status = kvspace._L().kvspaceResolveOffset(space._kv, *kvspace.key_arguments(path), ctypes.byref(offset))
    if status:
        raise OSError(-status, path)
    return offset.value


def _layout(space, path):
    offset = value_offset(space, path)
    address = space._address(offset)
    length = ctypes.c_uint64.from_address(address).value
    attributes = ctypes.c_uint16.from_address(address + 8).value
    attribute = ctypes.string_at(address + kvspace.HEAD_LENGTH + length, attributes)
    if ctypes.c_uint8.from_address(address + 10).value or attribute[:3] != b"\x01" + (attributes - 3).to_bytes(2, "little"):
        raise ValueError(path)
    shape, dtype = decode_langtype(attribute[3:].decode())
    if math.prod(shape) * dtype.itemsize != length:
        raise ValueError(path)
    return offset + kvspace.HEAD_LENGTH, length, shape, dtype


def _value(space, path):
    offset, length, shape, dtype = _layout(space, path)
    buffer = (ctypes.c_ubyte * length).from_address(space._address(offset))
    return torch.frombuffer(buffer, dtype=dtype).view(shape)


def allocate_tensor(space, path, shape, dtype):
    if not space.initializing:
        raise RuntimeError("allocation requires initialization")
    kind = encode_langtype(shape, dtype)
    attribute = b"\x01" + len(kind).to_bytes(2, "little") + kind
    length = dtype.itemsize * math.prod(shape)
    offset = ctypes.c_uint64()
    status = kvspace._L().kvspaceRealloc(space._kv, *kvspace.key_arguments(path), length, len(attribute),
                                         ctypes.byref(offset))
    if status:
        raise OSError(-status, path)
    ctypes.memmove(space._address(offset.value) + kvspace.HEAD_LENGTH + length, attribute, len(attribute))


def write_tensor(space, path, value):
    allocate_tensor(space, path, value.shape, value.dtype)
    _value(space, path).copy_(value.detach())


def scalars(space, directory):
    return {name: _value(space, directory + name).item() for name in space.list(directory)}


class _SlotMapping(mmap.mmap):
    pass


def _slot(space, role, slot, access, names=None):
    root = f"/{role}/slot/{slot}/"
    fields = space.list(root) if names is None else names
    layouts = {name: _layout(space, root + name) for name in fields}
    start = min(offset for offset, _, _, _ in layouts.values())
    start -= start % mmap.ALLOCATIONGRANULARITY
    end = max(offset + length for offset, length, _, _ in layouts.values())
    with open(space.directory / "space.values.body", "r+b") as body:
        mapping = _SlotMapping(body.fileno(), end - start, access=access, offset=start)
    if access == mmap.ACCESS_COPY:
        mapping.guard = pin(space.directory, role, slot)
    return {name: torch.frombuffer(mapping, dtype=dtype, count=math.prod(shape), offset=offset - start).view(shape)
            for name, (offset, _, shape, dtype) in layouts.items()}


def _read_slot(space, role, slot, names=None):
    return _slot(space, role, slot, mmap.ACCESS_COPY, names)


def copy_tensor(name, target, value, non_blocking=False):
    if target.shape != value.shape or target.dtype != value.dtype:
        raise ValueError(name)
    target.copy_(value.detach(), non_blocking=non_blocking)


def copy_fields(destination, fields, non_blocking=False):
    if destination.keys() != fields.keys():
        raise ValueError("incomplete state")
    for name, value in fields.items():
        copy_tensor(name, destination[name], value, non_blocking)
