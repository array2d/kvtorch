"""Check standalone vision rings against real rows, including a mid-epoch restart."""
import json
import os
import tempfile
from importlib import import_module
from pathlib import Path

import torch

from kvtorch.kvspace import connect
from kvtorch.kvtorch import read_ring


def check(example):
    config = json.loads((example / "config.json").read_text())
    role = config["producers"][0]
    holder = import_module(f"tutorial.{example.name}.holder.__main__")
    loader = import_module(f"tutorial.{example.name}.{role}.__main__")
    produce = loader.synthesize if role == "synthesizer" else loader.load
    images, labels = loader.load_dataset(config["dataset"])
    settings = dict(holder.CONFIGURATION, processes=2, shared_device=False, compiled=False,
                    mixed_precision=False, batches_per_epoch=2, epochs=2)
    batch = settings["local_batch"] * settings["processes"]
    model = holder.MODEL
    assert model["num_classes"] == config["model"]["num_classes"]
    fields = ["sample", "image"]
    if config["dataset"] == "semeion":
        fields.extend(["chosen_label", "rejected_label"])
    elif config["dataset"] != "mnist":
        fields.append("target")
    initial = holder.initial_state(settings)
    extra = {}
    if config["dataset"] == "semeion":
        extra["frozen"] = holder.frozen_parameters(initial)
    if config["dataset"] == "mnist":
        extra["frozen"] = holder.teacher(holder.VisionTransformer(**model), dict(dataset="mnist", model=model))
    for consumed in (0, 1):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "run"
            initial["consumed"].fill_(consumed)
            holder.initialize(directory, settings, model, initial, **extra)
            produce(directory)
            with connect(directory) as space:
                for number in range(consumed + 1, 5):
                    epoch, offset = divmod(number - 1, 2)
                    generator = torch.Generator().manual_seed(settings["seed"] + epoch)
                    ids = torch.randperm(len(images), generator=generator)[offset * batch:(offset + 1) * batch]
                    values = read_ring(space, role, number, fields)
                    assert torch.equal(values["sample"], ids)
                    expected = loader.image_batch(images, ids, model["image_size"])
                    if role == "synthesizer":
                        generator.manual_seed(settings["seed"] + number - 1)
                        noise = torch.randn(expected.shape, generator=generator)
                        expected.add_(noise, alpha=config["noise_scale"]).clamp_(0, 1)
                    assert torch.equal(values["image"], expected)
                    if "target" in fields:
                        assert torch.equal(values["target"], labels[ids])
                    if "chosen_label" in fields:
                        assert torch.equal(values["chosen_label"], labels[ids])
                        assert torch.equal(values["rejected_label"], (labels[ids] + 1) % model["num_classes"])
                    del values
    print(f"PASS {example.name} standalone rows and restart")


if __name__ == "__main__":
    os.environ.pop("KVTORCH_CLUSTER", None)
    torch.set_num_threads(1)
    for example in sorted((Path(__file__).resolve().parents[1] / "tutorial").glob("[1-9]-*")):
        check(example)
