import torch

from kvtorch.host_tensor_mapping import allocate_tensor


def state_fields(model, optimizer, extra=None):
    fields = {}
    for name, parameter in model.named_parameters():
        fields[f"parameter.{name}"] = parameter.detach()
        fields[f"gradient_present.{name}"] = torch.tensor(parameter.grad is not None, dtype=torch.bool)
        fields[f"gradient.{name}"] = (parameter.grad.detach() if parameter.grad is not None
                                      else torch.zeros_like(parameter))
    for number, group in enumerate(optimizer.param_groups):
        fields[f"learning_rate.{number}"] = torch.tensor(group["lr"], dtype=torch.float64)
    for name, parameter in model.named_parameters():
        state = optimizer.state.get(parameter, {})
        fields[f"optimizer.{name}.step"] = torch.as_tensor(float(state.get("step", 0.0)), dtype=torch.float64)
        fields[f"optimizer.{name}.exp_avg"] = state.get("exp_avg", torch.zeros_like(parameter)).detach()
        fields[f"optimizer.{name}.exp_avg_sq"] = state.get("exp_avg_sq", torch.zeros_like(parameter)).detach()
    if extra:
        for name, value in extra.items():
            fields[name] = torch.as_tensor(value).detach()
    return fields


def reserve_state(space, model, optimizer, extra=None):
    for name, parameter in model.named_parameters():
        allocate_tensor(space, f"/training/parameter.{name}", tuple(parameter.shape), parameter.dtype)
        allocate_tensor(space, f"/training/gradient_present.{name}", (), torch.bool)
        allocate_tensor(space, f"/training/gradient.{name}", tuple(parameter.shape), parameter.dtype)
        allocate_tensor(space, f"/training/optimizer.{name}.step", (), torch.float64)
        allocate_tensor(space, f"/training/optimizer.{name}.exp_avg", tuple(parameter.shape), parameter.dtype)
        allocate_tensor(space, f"/training/optimizer.{name}.exp_avg_sq", tuple(parameter.shape), parameter.dtype)
    for number in range(len(optimizer.param_groups)):
        allocate_tensor(space, f"/training/learning_rate.{number}", (), torch.float64)
    if extra:
        for name, value in extra.items():
            tensor = torch.as_tensor(value)
            allocate_tensor(space, f"/training/{name}", tuple(tensor.shape), tensor.dtype)
