import ctypes
import struct

import kvspace
import torch

from kvtorch.host_tensor_mapping import decode_langtype, encode_langtype

device_memory_storage = 3

_library = ctypes.CDLL("libdeepx_heap_cuda.so")


class _Mapping(ctypes.Structure):
    _fields_ = [("address", ctypes.c_void_p), ("length", ctypes.c_uint64)]


class _Handle(ctypes.Structure):
    _fields_ = [("endpoint", ctypes.c_uint8 * 24), ("allocation", ctypes.c_uint8 * 32),
                ("capacity", ctypes.c_uint64), ("device", ctypes.c_uint8 * 16),
                ("offset", ctypes.c_uint64), ("length", ctypes.c_uint64)]


_library.deepxCudaAllocate.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.POINTER(_Mapping))]
_library.deepxCudaExport.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_Mapping), ctypes.POINTER(_Handle)]
_library.deepxCudaOpen.argtypes = [ctypes.POINTER(_Handle), ctypes.POINTER(ctypes.POINTER(_Mapping))]
_library.deepxCudaClose.argtypes = [ctypes.POINTER(_Mapping)]


def _contiguous_stride(shape):
    stride, running = [], 1
    for dimension in reversed(shape):
        stride.insert(0, running)
        running *= dimension
    return tuple(stride)


def _tensor_from_mapping(mapping, shape, dtype):
    storage = torch._C._construct_storage_from_data_pointer(
        mapping.contents.address, torch.device("cuda", torch.cuda.current_device()), mapping.contents.length)
    return torch.empty(0, dtype=dtype, device="cuda").set_(storage, 0, shape, _contiguous_stride(shape))


class device_tensor_mapping:
    def __init__(self, tensor, mapping, owner=None):
        self.tensor = tensor
        self._mapping = mapping
        self._owner = owner

    def close(self):
        _library.deepxCudaClose(self._mapping)
        self._mapping = None
        self.tensor = None


def allocate_device_tensor(path, shape, dtype):
    return torch.empty(shape, dtype=dtype, device="cuda")


def publish_device_tensor(space, path, tensor):
    mapping = ctypes.POINTER(_Mapping)()
    status = _library.deepxCudaAllocate(tensor.nbytes, ctypes.byref(mapping))
    if status:
        raise OSError(-status, path)
    handle = _Handle()
    owner = ctypes.c_void_p()
    status = _library.deepxCudaExport(ctypes.byref(owner), mapping, ctypes.byref(handle))
    if status:
        raise OSError(-status, path)
    view = _tensor_from_mapping(mapping, tensor.shape, tensor.dtype)
    view.copy_(tensor.detach())
    kind = encode_langtype(tensor.shape, tensor.dtype)
    space.set(path, bytes(handle), b"\x01" + len(kind).to_bytes(2, "little") + kind, device_memory_storage)
    return device_tensor_mapping(view, mapping, owner)


def borrow_device_tensor(space, path):
    raw = space.get(path)
    body_length = struct.unpack("<Q", raw[:8])[0]
    attributes_length = struct.unpack("<H", raw[8:10])[0]
    storage = raw[10]
    if storage != device_memory_storage or body_length != ctypes.sizeof(_Handle):
        raise ValueError(path)
    body = raw[kvspace.HEAD_LENGTH:kvspace.HEAD_LENGTH + body_length]
    attribute = raw[kvspace.HEAD_LENGTH + body_length:kvspace.HEAD_LENGTH + body_length + attributes_length]
    if attribute[:3] != b"\x01" + (attributes_length - 3).to_bytes(2, "little"):
        raise ValueError(path)
    shape, dtype = decode_langtype(attribute[3:].decode())
    handle = _Handle.from_buffer_copy(body)
    mapping = ctypes.POINTER(_Mapping)()
    status = _library.deepxCudaOpen(ctypes.byref(handle), ctypes.byref(mapping))
    if status:
        raise OSError(-status, path)
    return device_tensor_mapping(_tensor_from_mapping(mapping, shape, dtype), mapping)
