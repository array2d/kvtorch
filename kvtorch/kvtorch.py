import math
import mmap
import weakref
from contextlib import contextmanager
from pathlib import Path

import deepx_heap_cuda
import torch

from . import kvspace as kvspace_protocol
from .keys import field_path, fields as tree_fields


def encode_langtype(shape, dtype):
    dimensions = "[" + ",".join(map(str, shape)) + "]" if shape else ""
    return (dimensions + str(dtype).removeprefix("torch.")).encode()


def decode_langtype(text, length):
    dimensions, _, datatype = text.rpartition("]")
    shape = tuple(map(int, dimensions[1:].split(","))) if dimensions else ()
    dtype = getattr(torch, datatype)
    if math.prod(shape) * dtype.itemsize != length:
        raise ValueError(text)
    return shape, dtype


def _host_tensor(body, kind):
    shape, dtype = decode_langtype(kind.decode(), len(body))
    return torch.frombuffer(body, dtype=dtype).view(shape)


def _value(kvspace, path):
    value = kvspace_protocol.inline_value(kvspace, path)
    return _host_tensor(value.body, value.get_attr(kvspace_protocol.LANGTYPE))


def publish_rank_step(directory, local, number, sample, loss, pod, accumulation=1):
    value = loss.detach().float().item()
    if not math.isfinite(value):
        raise ValueError("non-finite rank loss")
    rank = torch.distributed.get_rank()
    root = f"/pod/@uint32:{pod}/rank/@uint32:{rank}/"
    with kvspace_protocol.connect(directory) as kvspace:
        if _value(kvspace, root + "local").item() != local:
            raise ValueError("local rank mismatch")
        _value(kvspace, root + "sample").copy_(sample)
        _value(kvspace, root + "loss").fill_(value)
        return kvspace_protocol.publish_step(kvspace, root + "published", number, accumulation)


def allocate_tensor(kvspace, path, shape, dtype):
    if not kvspace.initializing:
        raise RuntimeError("allocation requires initialization")
    return kvspace.allocate(path, dtype.itemsize * math.prod(shape), {kvspace_protocol.LANGTYPE: encode_langtype(shape, dtype)})


def write_tensor(kvspace, path, value):
    target = allocate_tensor(kvspace, path, value.shape, value.dtype)
    torch.frombuffer(target.body, dtype=value.dtype).view(value.shape).copy_(value.detach())


def frozen_parameters(fields, frozen=None):
    """Choose a frozen model at step zero and validate its layout on resume."""
    parameters = {key: value for key, value in fields.items() if key.startswith("parameter.")}
    if frozen is None:
        if fields["consumed"].item():
            raise ValueError("resuming requires the original frozen parameters")
        frozen = parameters
    if frozen.keys() != parameters.keys():
        raise ValueError("incomplete frozen model")
    for key, value in frozen.items():
        if value.shape != parameters[key].shape or value.dtype != parameters[key].dtype:
            raise ValueError(key)
    return frozen


def read_frozen_parameters(kvspace):
    """Read an independent copy of the immutable reference or teacher."""
    names = kvspace.list("/frozen/")
    if not names:
        raise ValueError("missing frozen parameters")
    return {name: _value(kvspace, "/frozen/" + name).clone() for name in names}


def scalars(kvspace, directory):
    return {name: _value(kvspace, directory + name).item() for name in kvspace.list(directory)}


def _host_views(layout):
    return {name: _host_tensor(body, kind) for name, (body, kind) in layout.items()}


def _read_slot(kvspace, role, slot, names=None):
    return _host_views(kvspace_protocol.map_slot(kvspace, role, slot, mmap.ACCESS_COPY, names))


def copy_tensor(name, target, value, non_blocking=False):
    if target.shape != value.shape or target.dtype != value.dtype:
        raise ValueError(name)
    target.copy_(value.detach(), non_blocking=non_blocking)


def copy_fields(destination, fields, non_blocking=False):
    if destination.keys() != fields.keys():
        raise ValueError("incomplete state")
    for name, value in fields.items():
        copy_tensor(name, destination[name], value, non_blocking)


def reserve_slots(kvspace, name, capacity, fields, *, indexed=False):
    for slot in range(capacity):
        index = f"@uint8:{slot}" if indexed else str(slot)
        for field, value in fields.items():
            path = field_path(field) if indexed else field
            allocate_tensor(kvspace, f"/{name}/slot/{index}/{path}", value.shape, value.dtype)


def reserve_state(kvspace, name, fields, number=0, *, indexed=False):
    reserve_slots(kvspace, name, 2, fields, indexed=indexed)
    copy_fields(_host_views(kvspace_protocol.map_slot(kvspace, name, number % 2, mmap.ACCESS_WRITE)), fields)
    write_tensor(kvspace, f"/{name}/published", torch.tensor(number, dtype=torch.uint64))


@contextmanager
def publishing_state(directory, name, number):
    with kvspace_protocol.state_destination(directory, name, number) as layout:
        yield _host_views(layout)


def commit_state(directory, name, number, fields):
    with publishing_state(directory, name, number) as destination:
        copy_fields(destination, fields)


def read_state(kvspace, name, names=None):
    return _read_slot(kvspace, name, kvspace_protocol.published_number(kvspace, name) % 2, names)


def _capacity(kvspace):
    return _value(kvspace, "/configuration/ring_capacity").item()


def reserve_ring(kvspace, name, fields, consumed=0):
    write_tensor(kvspace, f"/{name}/written", torch.tensor(consumed, dtype=torch.uint64))
    reserve_slots(kvspace, name, _capacity(kvspace), fields)


def write_ring(directory, name, number, fields):
    with kvspace_protocol.exclusive(directory, name + ".publish"):
        counter = f"/{name}/written"
        with kvspace_protocol.connect(directory) as kvspace:
            if number != kvspace_protocol.load_counter(kvspace, counter) + 1:
                raise ValueError((name, number))
            capacity = _capacity(kvspace)
        kvspace_protocol.watch_reach(directory, "/training/published", number - capacity)
        with kvspace_protocol.publishing_slot(directory, name, number % capacity, counter, number) as destination:
            copy_fields(_host_views(destination), fields)


def read_ring(kvspace, name, number, fields):
    if not kvspace_protocol.published_number(kvspace, "training") < number <= kvspace_protocol.load_counter(kvspace, f"/{name}/written"):
        raise ValueError((name, number))
    return _read_slot(kvspace, name, number % _capacity(kvspace), fields)


def _unmap(device, mapping, guard):
    with torch.cuda.device(device):
        mapping.close()


class _Storage:
    def __init__(self, mapping, guard):
        self.__cuda_array_interface__ = dict(shape=(mapping.length,), typestr="|u1",
                                             data=(mapping.address, False), version=3)
        weakref.finalize(self, _unmap, torch.cuda.current_device(), mapping, guard)


def batch_field(name):
    return name.startswith("gradient.") or name in ("metrics", "scaler.scale", "scaler._growth_tracker")


def reserve_device(kvspace, groups):
    write_tensor(kvspace, "/device/ready", torch.tensor(0, dtype=torch.uint64))
    for group, fields in groups.items():
        offset = 0
        for name, tensor in sorted(fields.items()):
            kind = encode_langtype(tensor.shape, tensor.dtype)
            kvspace_protocol.reserve_device_field(kvspace, group, name, offset, tensor.nbytes, kind)
            offset += (tensor.nbytes + 255) // 256 * 256


def _contiguous_strides(shape):
    strides = []
    step = 1
    for size in reversed(shape):
        strides.append(step)
        step *= size
    return tuple(reversed(strides))


def _device_views(mapping, fields, guard=None):
    storage = torch.as_tensor(_Storage(mapping, guard), device="cuda").untyped_storage()
    views = {}
    for name, (handle, kind) in fields.items():
        shape, dtype = decode_langtype(kind, handle.length)
        if handle.offset % dtype.itemsize:
            raise ValueError(name)
        view = torch.empty(0, dtype=dtype, device="cuda")
        views[name] = view.set_(storage, handle.offset // dtype.itemsize, shape, _contiguous_strides(shape))
    return views


def reserve_live_tensors(kvspace, specification, exchange):
    if exchange is None:
        for path, (shape, dtype) in specification.items():
            allocate_tensor(kvspace, path, shape, dtype)
        return
    offset = 0
    layout = {}
    for path, (shape, dtype) in specification.items():
        length = math.prod(shape) * dtype.itemsize
        layout[path] = offset, length, encode_langtype(shape, dtype)
        offset += (length + 255) // 256 * 256
    if not offset:
        return
    with deepx_heap_cuda.allocate(offset) as allocation:
        handle = exchange.export(allocation)
        for path, (start, length, kind) in layout.items():
            handle.offset, handle.length = start, length
            kvspace_protocol.write_device_handle(kvspace, path, handle, kind)


def live_tensors(kvspace, paths, device, writable):
    values = {path: kvspace.xvalue(path) for path in paths}
    if not values:
        return {}
    if device == "cpu":
        bodies = kvspace.map_bodies(values, mmap.ACCESS_WRITE if writable else mmap.ACCESS_READ)
        return {path: _host_tensor(body, values[path].get_attr(kvspace_protocol.LANGTYPE))
                for path, body in bodies.items()}
    fields = {path: kvspace_protocol.device_handle(value) for path, value in values.items()}
    handle = deepx_heap_cuda.Handle.from_buffer_copy(next(iter(fields.values()))[0])
    handle.offset, handle.length = 0, _slot_length(fields)
    acquire = deepx_heap_cuda.open if writable else deepx_heap_cuda.open_read_only
    with torch.cuda.device(device):
        torch.empty(1, device="cuda")
        return _device_views(acquire(handle), fields)


def replica_layout(directory):
    with kvspace_protocol.connect(directory / "model") as kvspace:
        layout = {name: _value(kvspace, path).tolist() for name, path in tree_fields(kvspace, "/layout/")}
    return {name: (record[0], record[1]) for name, record in layout.items()}


def replica_fields(layout):
    result = {}
    for name, (shape, stride) in layout.items():
        for field in ("parameter." + name, "gradient." + name, "optimizer." + name + ".exp_avg",
                      "optimizer." + name + ".exp_avg_sq"):
            result[field] = shape, stride
        result["optimizer." + name + ".step"] = (), ()
    return result


def replica_views(directory, layout, local, writable):
    fields = replica_fields(layout)
    paths = {name: "/live/" + field_path(name) for name in fields}
    with kvspace_protocol.connect(directory / f"replica-{local}") as kvspace:
        tensors = live_tensors(kvspace, paths.values(), local, writable)
    return {name: tensors[paths[name]].as_strided(*fields[name]) for name in fields}


def bind_replica(model, fields, learning_rate, initialize):
    parameters = {}
    for name, parameter in model.named_parameters():
        weight = fields["parameter." + name]
        if initialize:
            copy_tensor(name, weight, parameter)
        parameters[name] = weight
    model.load_state_dict(parameters, assign=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, fused=True)
    for name, parameter in model.named_parameters():
        parameter.grad = fields["gradient." + name]
        optimizer.state[parameter] = {kind: fields["optimizer." + name + "." + kind]
                                      for kind in ("exp_avg", "exp_avg_sq", "step")}
    return optimizer


def register_replica(directory, model, local, learning_rate, step, digest=None):
    if local == 0:
        with kvspace_protocol.connect(directory / "model", create=True) as kvspace:
            for name, parameter in model.named_parameters():
                if parameter.dtype != torch.float32 or not parameter.ndim:
                    raise ValueError(name)
                write_tensor(kvspace, "/layout/" + field_path(name),
                             torch.tensor([parameter.shape, parameter.stride()]))
            if digest is not None:
                write_tensor(kvspace, "/source", torch.tensor(list(bytes.fromhex(digest)), dtype=torch.uint8))
                write_tensor(kvspace, "/state_sha256", torch.zeros(32, dtype=torch.uint8))
            write_tensor(kvspace, "/device/ready", torch.tensor(0, dtype=torch.uint64))
        with kvspace_protocol.connect(directory) as kvspace:
            kvspace_protocol.store_counter(kvspace, "/control/ready", 1)
    torch.distributed.barrier(device_ids=[local])
    kvspace_protocol.watch_reach(directory / "model", "/device/ready", 1)
    fields = replica_views(directory, replica_layout(directory), local, True)
    return bind_replica(model, fields, learning_rate, step == 0)


def _slot_length(fields):
    return max(handle.offset + handle.length for handle, _ in fields.values())


def _allocate_device_slot(exchange, fields, source):
    mapping = deepx_heap_cuda.allocate(_slot_length(fields))
    views = _device_views(mapping, fields)
    if source is not None:
        for name, target in views.items():
            copy_tensor(name, target, source[name])
    return exchange.export(mapping)


@contextmanager
def own_device_storage(directory):
    torch.cuda.synchronize()
    with kvspace_protocol.exclusive(directory, "device"), deepx_heap_cuda.Exchange() as exchange:
        with kvspace_protocol.serialize(directory, "device.update"):
            with kvspace_protocol.connect(Path(directory) / "checkpoint") as archive:
                state = read_state(archive, "training")
            with kvspace_protocol.connect(directory) as kvspace:
                kvspace_protocol.store_counter(kvspace, "/device/ready", 0)
                if state["consumed"].item() != kvspace_protocol.load_counter(kvspace, "/training/published"):
                    raise RuntimeError("device state lost beyond checkpoint, rebuild with --resume-from in a new directory")
                positions = dict(model=state["step"].item(), gradient=state["consumed"].item())
                layouts = {(group, slot): kvspace_protocol.device_layout(kvspace, group, slot)
                           for group in positions for slot in range(2)}
            handles = {}
            for (group, slot), fields in layouts.items():
                source = state if positions[group] % 2 == slot else None
                handles[group, slot] = _allocate_device_slot(exchange, fields, source)
            del source, state
            kvspace_protocol.publish_device_handles(directory, layouts, handles)
        try:
            yield
        finally:
            with kvspace_protocol.connect(directory) as kvspace:
                kvspace_protocol.store_counter(kvspace, "/device/ready", 0)


def _map_device_slot(kvspace, group, slot, writable, names=None):
    if not kvspace_protocol.load_counter(kvspace, "/device/ready"):
        raise RuntimeError("device storage is offline")
    fields = kvspace_protocol.device_layout(kvspace, group, slot, names)
    guard = None if writable else kvspace_protocol.pin(kvspace.directory, "device." + group, slot)
    handle = deepx_heap_cuda.Handle.from_buffer_copy(next(iter(fields.values()))[0])
    handle.offset, handle.length = 0, _slot_length(fields)
    acquire = deepx_heap_cuda.open if writable else deepx_heap_cuda.open_read_only
    return _device_views(acquire(handle), fields, guard)


class TrainingDeviceWriter:
    def __init__(self, directory, parameter):
        self.directory = directory
        self.identity = kvspace_protocol.device_root("model", 0) + "parameter." + parameter
        self.handle = None
        self.refresh()

    def refresh(self):
        with kvspace_protocol.connect(self.directory) as kvspace:
            handle = bytes(kvspace.xvalue(self.identity).body)
            if handle == self.handle:
                return False
            self.weights = [_map_device_slot(kvspace, "model", slot, True) for slot in range(2)]
            self.gradients = [_map_device_slot(kvspace, "gradient", slot, True) for slot in range(2)]
            self.handle = handle
            return True


def read_device_state(kvspace, group, names=None):
    number = kvspace_protocol.load_counter(kvspace, "/training/published")
    if group == "model":
        number = _value(kvspace, f"/training/slot/{number % 2}/step").item()
    return _map_device_slot(kvspace, group, number % 2, False, names)


def read_training_state(kvspace):
    return {**read_state(kvspace, "training"), **read_device_state(kvspace, "model"),
            **read_device_state(kvspace, "gradient")}


def open_tensor(directory, name):
    torch.cuda.synchronize()
    with kvspace_protocol.connect(directory) as kvspace:
        group = "gradient" if batch_field(name) else "model"
        return read_device_state(kvspace, group, (name,))[name]


def initialize_adamw(model, optimizer):
    if not isinstance(optimizer, torch.optim.AdamW) or optimizer.state:
        raise ValueError("binding requires a fresh AdamW optimizer")
    groups = {parameter: group for group in optimizer.param_groups for parameter in group["params"]}
    count = sum(len(group["params"]) for group in optimizer.param_groups)
    if groups.keys() != set(model.parameters()) or len(groups) != count:
        raise ValueError("AdamW must own every model parameter exactly once")
    for parameter in model.parameters():
        group = groups[parameter]
        device = parameter.device if group["capturable"] or group["fused"] else "cpu"
        state = dict(step=torch.zeros((), device=device, dtype=torch.float32),
                     exp_avg=torch.zeros_like(parameter), exp_avg_sq=torch.zeros_like(parameter))
        if group["amsgrad"]:
            state["max_exp_avg_sq"] = torch.zeros_like(parameter)
        optimizer.state[parameter] = state


def training_progress(model, optimizer, scaler, **progress):
    fields = {key: torch.as_tensor(value).detach() for key, value in progress.items()}
    if scaler.is_enabled():
        fields["scaler.growth_factor"] = torch.tensor(scaler.get_growth_factor(), dtype=torch.float64)
        fields["scaler.backoff_factor"] = torch.tensor(scaler.get_backoff_factor(), dtype=torch.float64)
        fields["scaler.growth_interval"] = torch.tensor(scaler.get_growth_interval())
    for number, group in enumerate(optimizer.param_groups):
        fields[f"learning_rate.{number}"] = torch.tensor(group["lr"], dtype=torch.float64)
    for name, parameter in model.named_parameters():
        fields[f"gradient_present.{name}"] = torch.tensor(parameter.grad is not None)
        fields[f"optimizer.{name}.step"] = optimizer.state[parameter]["step"].detach()
    return fields


def live_training_fields(model, optimizer, scaler, **progress):
    fields = training_progress(model, optimizer, scaler, **progress)
    if scaler.is_enabled():
        initial = scaler.state_dict()
        fields["scaler.scale"] = torch.tensor(initial["scale"], dtype=torch.float32)
        fields["scaler._growth_tracker"] = torch.tensor(initial["_growth_tracker"], dtype=torch.int32)
    for name, buffer in model.named_buffers():
        fields[f"buffer.{name}"] = buffer.detach()
    for name, parameter in model.named_parameters():
        fields[f"parameter.{name}"] = parameter.detach()
        gradient = parameter.grad
        fields[f"gradient.{name}"] = gradient.detach() if gradient is not None else torch.zeros_like(parameter)
        for key, value in optimizer.state[parameter].items():
            fields[f"optimizer.{name}.{key}"] = value.detach()
    return fields


@torch.no_grad()
def restore_adamw(model, optimizer, scaler, state):
    initialize_adamw(model, optimizer)
    scaler.load_state_dict({key: state[f"scaler.{key}"].item() for key in scaler.state_dict()})
    optimizer.zero_grad(set_to_none=True)
    for number, group in enumerate(optimizer.param_groups):
        group["lr"] = state[f"learning_rate.{number}"].item()
    for name, buffer in model.named_buffers():
        copy_tensor(name, buffer, state[f"buffer.{name}"])
    for name, parameter in model.named_parameters():
        copy_tensor(name, parameter, state[f"parameter.{name}"])
        for key, target in optimizer.state[parameter].items():
            copy_tensor(name, target, state[f"optimizer.{name}.{key}"])
        if state["accumulated"].item() and state[f"gradient_present.{name}"].item():
            parameter.grad = state[f"gradient.{name}"].to(parameter.device, copy=True)


class RegisteredAdamW(torch.optim.AdamW):
    def __init__(self, model, scaler, state, directory):
        self.storage = TrainingDeviceWriter(directory, next(model.named_parameters())[0])
        current = self.storage.weights[state["step"].item() % 2]
        gradients = self.storage.gradients[state["consumed"].item() % 2]
        model.load_state_dict({name: current[f"parameter.{name}"] for name, _ in model.named_parameters()},
                              assign=True)
        self.parameters = dict(model.named_parameters())
        super().__init__(self.parameters.values(), lr=state["learning_rate.0"].item(), foreach=False)
        if scaler.is_enabled():
            state = state | gradients
            scaler.load_state_dict({key: state[f"scaler.{key}"].item() for key in scaler.state_dict()})
        for name, parameter in self.parameters.items():
            self.state[parameter] = dict(step=state[f"optimizer.{name}.step"].clone(),
                                         exp_avg=current[f"optimizer.{name}.exp_avg"],
                                         exp_avg_sq=current[f"optimizer.{name}.exp_avg_sq"])
            if state["accumulated"].item() and state[f"gradient_present.{name}"].item():
                parameter.grad = gradients[f"gradient.{name}"]

    def batch_metrics(self, number, scaler):
        target = self.storage.gradients[number % 2]
        if scaler.is_enabled():
            copy_tensor("scaler.scale", target["scaler.scale"], scaler._scale)
            copy_tensor("scaler._growth_tracker", target["scaler._growth_tracker"], scaler._growth_tracker)
        return target["metrics"]

    def _bind(self, parameter, name, target):
        parameter.data = target[f"parameter.{name}"]
        torch.autograd.graph.increment_version(parameter)
        self.state[parameter].update(exp_avg=target[f"optimizer.{name}.exp_avg"],
                                     exp_avg_sq=target[f"optimizer.{name}.exp_avg_sq"])

    def prepare(self, release, number, step, updating):
        directory = self.storage.directory
        release.enter_context(kvspace_protocol.serialize(directory, "device.update"))
        if self.storage.refresh():
            for name, parameter in self.parameters.items():
                self._bind(parameter, name, self.storage.weights[step % 2])
        release.enter_context(kvspace_protocol.reclaim(directory, "device.gradient", number % 2))
        if updating:
            release.enter_context(kvspace_protocol.reclaim(directory, "device.model", (step + 1) % 2))
        for name, parameter in self.parameters.items():
            parameter.grad = self.storage.gradients[number % 2][f"gradient.{name}"].zero_()

    @torch.no_grad()
    def step(self):
        group, = self.param_groups
        first_decay, second_decay = group["betas"]
        for name, parameter in self.parameters.items():
            state = self.state[parameter]
            step = int(state["step"].add_(1).item())
            target = self.storage.weights[step % 2]
            weight = target[f"parameter.{name}"]
            first = target[f"optimizer.{name}.exp_avg"]
            second = target[f"optimizer.{name}.exp_avg_sq"]
            gradient = parameter.grad
            torch.lerp(state["exp_avg"], gradient, 1 - first_decay, out=first)
            torch.mul(state["exp_avg_sq"], second_decay, out=second)
            second.addcmul_(gradient, gradient, value=1 - second_decay)
            torch.mul(parameter, 1 - group["lr"] * group["weight_decay"], out=weight)
            denominator = (second.sqrt() / (1 - second_decay ** step) ** 0.5).add_(group["eps"])
            weight.addcdiv_(first, denominator, value=-group["lr"] / (1 - first_decay ** step))
            self._bind(parameter, name, target)

