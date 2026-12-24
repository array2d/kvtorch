import torch

from kvtorch.host_tensor_mapping import copy_tensor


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
