import torch


def initialize_adamw(model, optimizer):
    for parameter in model.parameters():
        optimizer.state[parameter] = dict(step=torch.tensor(0.), exp_avg=torch.zeros_like(parameter),
                                          exp_avg_sq=torch.zeros_like(parameter))


def state_fields(model, optimizer, **progress):
    fields = {key: torch.as_tensor(value).detach() for key, value in progress.items()}
    for number, group in enumerate(optimizer.param_groups):
        fields[f"learning_rate.{number}"] = torch.tensor(group["lr"], dtype=torch.float64)
    for name, parameter in model.named_parameters():
        fields[f"parameter.{name}"] = parameter.detach()
        gradient = parameter.grad
        fields[f"gradient_present.{name}"] = torch.tensor(gradient is not None)
        fields[f"gradient.{name}"] = gradient.detach() if gradient is not None else torch.zeros_like(parameter)
        for key, value in optimizer.state[parameter].items():
            fields[f"optimizer.{name}.{key}"] = value.detach()
    return fields


@torch.no_grad()
def restore_adamw(model, optimizer, state):
    for number, group in enumerate(optimizer.param_groups):
        group["lr"] = state[f"learning_rate.{number}"].item()
    for name, parameter in model.named_parameters():
        parameter.copy_(state[f"parameter.{name}"])
        prefix = f"optimizer.{name}."
        optimizer.state[parameter] = dict(
            step=state[prefix + "step"].clone(),
            exp_avg=state[prefix + "exp_avg"].to(parameter.device, copy=True),
            exp_avg_sq=state[prefix + "exp_avg_sq"].to(parameter.device, copy=True))
        if state["accumulated"].item() and state[f"gradient_present.{name}"].item():
            parameter.grad = state[f"gradient.{name}"].to(parameter.device, copy=True)
