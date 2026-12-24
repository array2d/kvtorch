import ctypes
import math

import kvspace
import torch


def encode_langtype(shape, dtype):
    dimensions = "[" + ",".join(map(str, shape)) + "]" if shape else ""
    return (dimensions + str(dtype).removeprefix("torch.")).encode()


def decode_langtype(text):
    dimensions, _, datatype = text.rpartition("]")
    shape = tuple(map(int, dimensions[1:].split(","))) if dimensions else ()
    return shape, getattr(torch, datatype)


def _offset(space, path):
    offset = ctypes.c_uint64()
    status = kvspace._L().kvspaceResolveOffset(space._kv, *kvspace.key_arguments(path), ctypes.byref(offset))
    if status:
        raise OSError(-status, path)
    return offset.value


def _attribute(space, path):
    address = space._address(_offset(space, path))
    length = ctypes.c_uint64.from_address(address).value
    attributes = ctypes.c_uint16.from_address(address + 8).value
    storage = ctypes.c_uint8.from_address(address + 10).value
    body = address + kvspace.HEAD_LENGTH
    attribute = ctypes.string_at(body + length, attributes)
    if storage or attribute[:3] != b"\x01" + (attributes - 3).to_bytes(2, "little"):
        raise ValueError(path)
    return body, length, attribute


def borrowed_tensor(space, path):
    body, length, attribute = _attribute(space, path)
    shape, dtype = decode_langtype(attribute[3:].decode())
    buffer = (ctypes.c_ubyte * length).from_address(body)
    return torch.frombuffer(buffer, dtype=dtype).view(shape)


def allocate_tensor(space, path, shape, dtype):
    kind = encode_langtype(shape, dtype)
    attribute = b"\x01" + len(kind).to_bytes(2, "little") + kind
    element_size = torch.empty(0, dtype=dtype).element_size()
    body_length = element_size * math.prod(shape)
    offset = ctypes.c_uint64()
    encoded = path.encode()
    status = kvspace._L().kvspaceRealloc(space._kv, encoded, len(encoded), None, kvspace.KVSPACE_TEXT_STRICT,
                                         body_length, len(attribute), ctypes.byref(offset))
    if status:
        raise OSError(-status, path)
    address = space._address(offset.value)
    ctypes.memmove(address + kvspace.HEAD_LENGTH + body_length, attribute, len(attribute))
    return borrowed_tensor(space, path)


def write_tensor(space, path, value):
    allocate_tensor(space, path, tuple(value.shape), value.dtype).copy_(value.detach())


def scalars(space, directory):
    return {name: borrowed_tensor(space, directory + name).item() for name in space.list(directory)}


def copy_fields(space, directory, fields):
    if set(space.list(directory)) != fields.keys():
        raise ValueError(directory)
    for name, value in fields.items():
        destination = borrowed_tensor(space, directory + name)
        if destination.shape != value.shape or destination.dtype != value.dtype:
            raise ValueError(name)
        destination.copy_(value.detach())
