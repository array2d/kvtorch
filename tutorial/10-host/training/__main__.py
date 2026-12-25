"""One CPU training step is one KVSpace publication."""

import argparse
import os
import sys
from pathlib import Path

import torch
from torch import nn

from kvtorch.activations import saved_tensors
from kvtorch.config import read_config, write_config
from kvtorch.kvspace import connect, published_number
from kvtorch.kvtorch import (
    copy_tensor,
    initialize_adamw,
    live_training_fields,
    publishing_state,
    read_state,
    reserve_state,
)


if __package__:
    from . import distributed_train as data
else:
    import distributed_train as data


def network(features, hidden, dropout):
    return nn.Sequential(nn.Linear(features, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
                         nn.Dropout(dropout), nn.Linear(hidden, 1))


def adamw(model, config):
    options = config["optimizer"]
    if options["name"] != "AdamW":
        raise ValueError(options["name"])
    return torch.optim.AdamW(model.parameters(), lr=options["learning_rate"],
                             betas=tuple(options["betas"]), eps=options["epsilon"],
                             weight_decay=options["weight_decay"], foreach=False)


def batches(config):
    x, y = data.load_dataset(config["dataset"])
    order = data.indices(len(x), config["seed"], 1, config["batch_size"], config["steps"])
    return x, y, order[:, 0]


def compute(model, optimizer, x, target):
    prediction = model(x)
    loss = nn.functional.mse_loss(prediction, target)
    loss.backward()
    optimizer.step()
    return prediction.detach(), loss.detach()


def initialize(directory, *, steps=8, seed=117, batch_size=8, learning_rate=0.01,
               hidden=16, dropout=0.2, beta1=0.9, beta2=0.999,
               epsilon=1e-8, weight_decay=0.01, trace=False):
    if min(steps, hidden) < 1 or batch_size < 2:
        raise ValueError("positive dimensions and at least two samples required")
    config = dict(dataset="wine", steps=steps, seed=seed, batch_size=batch_size, trace=trace,
                  optimizer=dict(name="AdamW", learning_rate=learning_rate, betas=[beta1, beta2],
                                 epsilon=epsilon, weight_decay=weight_decay))
    x, y, order = batches(config)
    features = x.shape[1]
    architecture = dict(features=features, hidden=hidden, dropout=dropout)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = network(**architecture)
        optimizer = adamw(model, config)
        initialize_adamw(model, optimizer)
        fields = live_training_fields(
            model, optimizer, torch.amp.GradScaler("cpu", enabled=False),
            step=0, consumed=0, accumulated=0, rng=torch.get_rng_state(),
            x=torch.zeros(batch_size, features), target=torch.zeros(batch_size, 1),
            prediction=torch.zeros(batch_size, 1), loss=torch.zeros(()),
        )
        # Freeze step zero before the dry run changes BatchNorm and AdamW.
        fields = {key: value.clone() for key, value in fields.items()}
        for parameter in model.parameters():
            parameter.grad = torch.zeros_like(parameter)
        inputs, targets = x[order[0]], y[order[0]]
        with saved_tensors(fields, planning=True, trace=trace):
            compute(model, optimizer, inputs, targets)
    with connect(directory, create=True) as space:
        write_config(space, "/configuration/", config)
        write_config(space, "/model/", architecture)
        reserve_state(space, "training", fields, indexed=True)


def bind(model, config, previous, slot):
    # The published slot stays immutable, even if the writer dies during step().
    for key, value in previous.items():
        if key.startswith(("parameter.", "buffer.", "optimizer.", "learning_rate.")):
            copy_tensor(key, slot[key], value)
    weights = {name: slot[f"parameter.{name}"] for name, _ in model.named_parameters()}
    weights.update({name: slot[f"buffer.{name}"] for name, _ in model.named_buffers()})
    model.load_state_dict(weights, assign=True)
    optimizer = adamw(model, config)
    optimizer.param_groups[0]["lr"] = slot["learning_rate.0"].item()
    for name, parameter in model.named_parameters():
        parameter.grad = slot[f"gradient.{name}"].zero_()
        optimizer.state[parameter] = {
            key: slot[f"optimizer.{name}.{key}"] for key in ("step", "exp_avg", "exp_avg_sq")
        }
    return optimizer


def update(previous, slot, number, architecture, config, dataset):
    with torch.device("meta"):
        model = network(**architecture)
    optimizer = bind(model, config, previous, slot)
    torch.set_rng_state(previous["rng"])
    x, y, order = dataset
    rows = order[number - 1]
    torch.index_select(x, 0, rows, out=slot["x"])
    torch.index_select(y, 0, rows, out=slot["target"])
    with saved_tensors(slot, trace=config["trace"]):
        prediction, loss = compute(model, optimizer, slot["x"], slot["target"])
    slot["prediction"].copy_(prediction)
    slot["loss"].copy_(loss)
    for name, _ in model.named_parameters():
        slot[f"gradient_present.{name}"].fill_(True)
    slot["rng"].copy_(torch.get_rng_state())
    slot["step"].fill_(number)
    slot["consumed"].fill_(number)
    slot["accumulated"].zero_()


def train(directory, until=None):
    with connect(directory) as space:
        config = read_config(space, "/configuration/")
        architecture = read_config(space, "/model/")
        start = published_number(space, "training")
    dataset = batches(config)
    stop = config["steps"] if until is None else until
    if not start <= stop <= config["steps"]:
        raise ValueError("until must be between the published step and configured steps")
    with torch.random.fork_rng(devices=[]):
        for number in range(start + 1, stop + 1):
            with publishing_state(directory, "training", number) as slot:
                with connect(directory) as space:
                    previous = read_state(space, "training")
                update(previous, slot, number, architecture, config, dataset)
                del previous, slot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    init = commands.add_parser("init")
    init.add_argument("--steps", type=int, default=8)
    init.add_argument("--seed", type=int, default=117)
    init.add_argument("--learning-rate", type=float, default=0.01)
    init.add_argument("--trace", action="store_true")
    commands.add_parser("train").add_argument("--until", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "init":
        initialize(args.directory, steps=args.steps, seed=args.seed, learning_rate=args.learning_rate, trace=args.trace)
    else:
        train(args.directory, args.until)
    with connect(args.directory) as space:
        state = read_state(space, "training", ("loss",))
        print("published", published_number(space, "training"), "loss", state["loss"].item())


if __name__ == "__main__":
    if sys.argv[1:] == ["--download"]:
        for name in data.FILES:
            print(data.raw(name))
    elif os.environ.get("KVTORCH_CLUSTER"):
        data.main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    else:
        main()
