import torch

from kvtorch.host_tensor_mapping import copy_tensor
from kvtorch.shared_space import reclaim, serialize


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


def live_training_fields(model, optimizer, scaler, **progress):
    fields = {key: torch.as_tensor(value).detach() for key, value in progress.items()}
    for key, value in scaler.state_dict().items():
        fields[f"scaler.{key}"] = torch.tensor(value, dtype=torch.float64 if isinstance(value, float) else torch.int64)
    for number, group in enumerate(optimizer.param_groups):
        fields[f"learning_rate.{number}"] = torch.tensor(group["lr"], dtype=torch.float64)
    for name, buffer in model.named_buffers():
        fields[f"buffer.{name}"] = buffer.detach()
    for name, parameter in model.named_parameters():
        fields[f"parameter.{name}"] = parameter.detach()
        gradient = parameter.grad
        fields[f"gradient_present.{name}"] = torch.tensor(gradient is not None)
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
        from kvtorch.device_tensor_mapping import TrainingDeviceWriter

        self.storage = TrainingDeviceWriter(directory, next(model.named_parameters())[0])
        current = self.storage.weights[state["step"].item() % 2]
        model.load_state_dict({name: current[f"parameter.{name}"] for name, _ in model.named_parameters()},
                              assign=True)
        self.parameters = dict(model.named_parameters())
        super().__init__(self.parameters.values(), lr=state["learning_rate.0"].item(), foreach=False)
        scaler.load_state_dict({key: state[f"scaler.{key}"].item() for key in scaler.state_dict()})
        for name, parameter in self.parameters.items():
            self.state[parameter] = dict(step=state[f"optimizer.{name}.step"].clone(),
                                         exp_avg=current[f"optimizer.{name}.exp_avg"],
                                         exp_avg_sq=current[f"optimizer.{name}.exp_avg_sq"])
            if state["accumulated"].item() and state[f"gradient_present.{name}"].item():
                parameter.grad = self.storage.gradients[state["consumed"].item() % 2][f"gradient.{name}"]

    def _bind(self, parameter, name, target):
        parameter.data = target[f"parameter.{name}"]
        torch.autograd.graph.increment_version(parameter)
        self.state[parameter].update(exp_avg=target[f"optimizer.{name}.exp_avg"],
                                     exp_avg_sq=target[f"optimizer.{name}.exp_avg_sq"])

    def prepare(self, release, number, step, updating):
        directory = self.storage.directory
        release.enter_context(serialize(directory, "device.update"))
        if self.storage.refresh():
            for name, parameter in self.parameters.items():
                self._bind(parameter, name, self.storage.weights[step % 2])
        release.enter_context(reclaim(directory, "device.gradient", number % 2))
        if updating:
            release.enter_context(reclaim(directory, "device.model", (step + 1) % 2))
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
