import torch


def training_fields(model, optimizer, extra=None):
    fields = {}
    for name, parameter in model.named_parameters():
        fields[f"parameter.{name}"] = parameter.detach()
        fields[f"gradient_present.{name}"] = torch.tensor(parameter.grad is not None, dtype=torch.bool)
        fields[f"gradient.{name}"] = (parameter.grad.detach() if parameter.grad is not None
                                      else torch.zeros_like(parameter))
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    for number, group in enumerate(optimizer.param_groups):
        fields[f"learning_rate.{number}"] = torch.tensor(group["lr"], dtype=torch.float64)
    for parameter, state in optimizer.state.items():
        for name, value in state.items():
            key = f"optimizer.{names[id(parameter)]}.{name}"
            if name == "step":
                fields[key] = torch.as_tensor(float(value), dtype=torch.float64)
            elif isinstance(value, torch.Tensor):
                fields[key] = value.detach().clone()
            else:
                fields[key] = torch.tensor(value)
    if extra:
        for name, value in extra.items():
            fields[name] = torch.as_tensor(value).detach().clone()
    return fields


def reserve_fields(model, optimizer, extra=None):
    fields = {}
    for name, parameter in model.named_parameters():
        fields[f"parameter.{name}"] = torch.zeros_like(parameter)
        fields[f"gradient_present.{name}"] = torch.tensor(False, dtype=torch.bool)
        fields[f"gradient.{name}"] = torch.zeros_like(parameter)
        fields[f"optimizer.{name}.step"] = torch.tensor(0, dtype=torch.float64)
        fields[f"optimizer.{name}.exp_avg"] = torch.zeros_like(parameter)
        fields[f"optimizer.{name}.exp_avg_sq"] = torch.zeros_like(parameter)
    for number in range(len(optimizer.param_groups)):
        fields[f"learning_rate.{number}"] = torch.tensor(0, dtype=torch.float64)
    if extra:
        for name, value in extra.items():
            fields[name] = torch.zeros_like(torch.as_tensor(value))
    return fields
