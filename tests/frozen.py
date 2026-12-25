"""CPU-only recovery test for the DPO reference and distillation teacher."""

import tempfile
import unittest
from importlib import import_module
from pathlib import Path

import torch

from kvtorch.kvspace import connect
from kvtorch.kvtorch import commit_state, read_frozen_parameters, read_state


class FrozenTest(unittest.TestCase):
    def test_resume(self):
        for name, role, loader in (("5-dpo", "reference", "frozen_weights"),
                                   ("6-distill", "teacher", "teacher_weights")):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                holder = import_module(f"tutorial.{name}.holder.__main__")
                scorer = import_module(f"tutorial.{name}.{role}.__main__")
                settings = dict(holder.CONFIGURATION, processes=1, shared_device=False,
                                compiled=False, mixed_precision=False)
                run = Path(tmp) / "run"
                restored = Path(tmp) / "restored"
                fields = holder.initial_state(settings)
                holder.initialize(run, settings, holder.MODEL, fields)
                original = getattr(scorer, loader)(run, holder.MODEL)
                # Publish a checkpoint whose trainable parameters differ from step zero.
                for key, value in fields.items():
                    if key.startswith("parameter."):
                        value.add_(1)
                fields["consumed"].fill_(2)
                fields["step"].fill_(1)
                commit_state(run / "checkpoint", "training", 1, fields)
                holder.resume(restored, run / "checkpoint")
                frozen = getattr(scorer, loader)(restored, holder.MODEL)
                with connect(restored / "checkpoint") as archive:
                    saved = read_frozen_parameters(archive)
                    current = read_state(archive, "training")
                    self.assertEqual(current["consumed"].item(), 2)
                    for key, value in original.named_parameters():
                        path = "parameter." + key
                        self.assertTrue(torch.equal(value, frozen.get_parameter(key)))
                        self.assertTrue(torch.equal(value, saved[path]))
                        self.assertTrue(torch.equal(value + 1, current[path]))
                    del current


if __name__ == "__main__":
    unittest.main(verbosity=2)
