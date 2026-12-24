import ctypes

import kvspace
import torch


def encode_langtype(shape, dtype):
    dimensions = "[" + ",".join(map(str, shape)) + "]" if shape else ""
    return (dimensions + str(dtype).removeprefix("torch.")).encode()


def decode_langtype(text):
    dimensions, _, datatype = text.rpartition("]")
    shape = tuple(map(int, dimensions[1:].split(","))) if dimensions else ()
    return shape, getattr(torch, datatype)


def _address(space, path):
    offset = ctypes.c_uint64()
    status = kvspace._L().kvspaceResolveOffset(space._kv, *kvspace.key_arguments(path), ctypes.byref(offset))
    if status:
        raise OSError(-status, path)
    return space._address(offset.value)


def borrowed_tensor(space, path):
    address = _address(space, path)
    length = ctypes.c_uint64.from_address(address).value
    attributes = ctypes.c_uint16.from_address(address + 8).value
    storage = ctypes.c_uint8.from_address(address + 10).value
    body = address + kvspace.HEAD_LENGTH
    attribute = ctypes.string_at(body + length, attributes)
    if storage:
        raise ValueError(path)
    shape, dtype = decode_langtype(attribute[3:].decode())
    buffer = (ctypes.c_ubyte * length).from_address(body)
    return torch.frombuffer(buffer, dtype=dtype).view(shape)


def write_tensor(space, path, value):
    kind = encode_langtype(value.shape, value.dtype)
    space.set(path, b"\x00" * value.nbytes, b"\x01" + len(kind).to_bytes(2, "little") + kind)
    borrowed_tensor(space, path).copy_(value.detach())
