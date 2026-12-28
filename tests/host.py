import subprocess
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path

import kvlangxvalue
import kvspace
import torch

from kvtorch.activations import saved_tensors
from kvtorch.config import read_config, write_config
from kvtorch.kvspace import connect, published_number, watch_reach
from kvtorch.kvtorch import live_training_fields, publishing_state, read_state

host = import_module("tutorial.0-quickstart.training.__main__")


def snapshot(directory):
    with connect(directory) as space:
        current = published_number(space, "training")
        state = read_state(space, "training")
        assert current == state["step"].item() == state["consumed"].item()
        return {key: value.clone() for key, value in state.items()}


class HostTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name) / "run"

    def assert_fields(self, actual, expected):
        self.assertEqual(actual.keys(), expected.keys())
        for name, value in expected.items():
            torch.testing.assert_close(actual[name], value, rtol=0, atol=0,
                                       msg=lambda detail: f"{name}\n{detail}")

    def test_typed_keys_and_values(self):
        host.initialize(self.run_dir, trace=True)
        host.train(self.run_dir, until=1)
        with connect(self.run_dir) as space:
            def native_types(root):
                entries = space.list_members(root)
                return {entries.members[i].type for i in range(entries.count)}

            self.assertEqual(native_types("/training/slot/"), {kvspace.KVSPACE_UINT8})
            root = "/training/slot/@uint8:1/"
            self.assertEqual(native_types(root + "parameter/"), {kvspace.KVSPACE_UINT32})
            self.assertEqual(native_types(root + "saved/"), {kvspace.KVSPACE_UINT32})
            self.assertEqual(native_types("/configuration/optimizer/betas/"), {kvspace.KVSPACE_UINT32})
            self.assertIsNone(space.get(root + "parameter/0/weight"))
            value = space.xvalue(root + "optimizer/@uint32:0/weight/exp_avg")
            self.assertEqual(value.get_attr(kvlangxvalue.LANGTYPE), b"[16,11]float32")
            self.assertEqual(value.body_length, 16 * 11 * 4)
            store = kvlangxvalue.Store(space)
            self.assertIs(store.read("/configuration/trace", "bool"), True)
            self.assertEqual(store.read("/configuration/optimizer/name", "[]char/utf8"), "AdamW")
            self.assertEqual(store.read("/configuration/optimizer/betas/@uint32:1", "float64"), 0.999)
            body = store.view(root + "optimizer/@uint32:0/weight/exp_avg", "[16,11]float32")
            self.assertEqual(torch.frombuffer(body, dtype=torch.float32).data_ptr(), value.body_address)
            subset = read_state(space, "training", ["optimizer.0.weight.exp_avg"])
            self.assertEqual(list(subset), ["optimizer.0.weight.exp_avg"])

    def test_composite_config(self):
        data = {"3": "text", 3: "integer", "@int64:3": "literal", False: True, 0.25: 12,
                "轨迹%": [{"id": i, "done": i == 11} for i in range(12)],
                "mask": torch.tensor([[True, False]])}
        with connect(self.run_dir, create=True) as space:
            write_config(space, "/input/", data)
            kvlangxvalue.Store(space).write("/input/label", "训练\0🙂")
            write_config(space, "/invalid/", [1, 2, 3])
            space.free("/invalid/@uint32:1")
        with connect(self.run_dir) as space:
            current = read_config(space, "/input/")
            self.assertTrue(torch.equal(current.pop("mask"), data.pop("mask")))
            self.assertEqual(current.pop("label"), "训练\0🙂")
            self.assertEqual(current, data)
            listing = space.list_members("/input/")
            self.assertEqual({listing.members[i].type for i in range(listing.count)},
                             {kvspace.KVSPACE_BOOL, kvspace.KVSPACE_INT64, kvspace.KVSPACE_STRING,
                              kvspace.KVSPACE_FLOAT64_E11M52})
            self.assertIn("%40int64:3", space.list("/input/"))
            with self.assertRaises(ValueError):
                write_config(space, "/input/", data)
            with self.assertRaises(ValueError):
                read_config(space, "/invalid/")

    def test_native(self):
        for trace in (False, True):
            directory = self.run_dir.with_name(str(trace))
            host.initialize(directory, steps=5, batch_size=6, hidden=7, seed=23,
                            learning_rate=0.003, beta2=0.987, dropout=0.3, trace=trace)
            with connect(directory) as space:
                config = read_config(space, "/configuration/")
                architecture = read_config(space, "/model/")
            self.assertEqual(config["optimizer"]["betas"][1], 0.987)
            self.assertEqual(architecture["dropout"], 0.3)
            torch.manual_seed(23)
            model = host.network(**architecture)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, betas=(0.9, 0.987), foreach=False)
            features, labels = host.data.load_dataset("wine")
            order = torch.randperm(len(features), generator=torch.Generator().manual_seed(23))
            for number in range(1, 6):
                optimizer.zero_grad(set_to_none=True)
                rows = order[(number - 1) * 6:number * 6]
                x, target = features[rows], labels[rows]
                prediction = model(x)
                loss = torch.nn.functional.mse_loss(prediction, target)
                loss.backward()
                optimizer.step()
                expected = live_training_fields(
                    model, optimizer, torch.amp.GradScaler("cpu", enabled=False),
                    step=number, consumed=number, accumulated=0, rng=torch.get_rng_state(),
                    x=x, target=target, prediction=prediction, loss=loss,
                )
                host.train(directory, until=number)
                state = snapshot(directory)
                self.assertTrue(torch.equal(expected["rng"], torch.get_rng_state()))
                with self.subTest(trace=trace, step=number):
                    self.assert_fields({k: v for k, v in state.items() if not k.startswith(("op.", "saved."))},
                                       expected)
                self.assertTrue(torch.equal(state["saved.0"], x))
                self.assertEqual(any("aten.mse_loss." in key for key in state), trace)

    def test_crash_and_restart(self):
        reference = self.run_dir.with_name("reference")
        host.initialize(reference, trace=True)
        host.train(reference)
        host.initialize(self.run_dir, trace=True)
        host.train(self.run_dir, until=3)
        before = snapshot(self.run_dir)
        code = """
import os, sys, torch
from importlib import import_module
host = import_module("tutorial.0-quickstart.training.__main__")
original = host.update
def crash(*args):
    original(*args)
    args[1]["parameter.0.weight"].fill_(999)
    os._exit(77)
host.update = crash
torch.set_num_threads(1)
host.train(sys.argv[1])
"""
        child = subprocess.run([sys.executable, "-c", code, self.run_dir], timeout=60)
        self.assertEqual(child.returncode, 77)
        self.assert_fields(snapshot(self.run_dir), before)
        subprocess.run([sys.executable, "-m", "tutorial.0-quickstart.training", self.run_dir, "train"],
                       check=True, timeout=60)
        self.assert_fields(snapshot(self.run_dir), snapshot(reference))

    def test_storage_binding(self):
        host.initialize(self.run_dir)
        with connect(self.run_dir) as space:
            previous = read_state(space, "training")
            architecture = read_config(space, "/model/")
            model = host.network(**architecture)
            config = read_config(space, "/configuration/")
        with publishing_state(self.run_dir, "training", 1) as slot:
            optimizer = host.bind(model, config, previous, slot)
            for name, parameter in model.named_parameters():
                self.assertEqual(parameter.data_ptr(), slot[f"parameter.{name}"].data_ptr())
                self.assertEqual(parameter.grad.data_ptr(), slot[f"gradient.{name}"].data_ptr())
                for key, value in optimizer.state[parameter].items():
                    self.assertEqual(value.data_ptr(), slot[f"optimizer.{name}.{key}"].data_ptr())
            for name, buffer in model.named_buffers():
                self.assertEqual(buffer.data_ptr(), slot[f"buffer.{name}"].data_ptr())
            del model, optimizer, parameter, buffer, value
            host.update(previous, slot, 1, architecture, config, host.batches(config))

    def test_reader_lifetime(self):
        host.initialize(self.run_dir)
        host.train(self.run_dir, until=1)
        with connect(self.run_dir) as space:
            retained = read_state(space, "training")["saved.0"][:1]
            retained.fill_(99)
        self.assertFalse(snapshot(self.run_dir)["saved.0"].eq(99).any())
        with self.assertRaisesRegex(RuntimeError, "still holds"):
            host.train(self.run_dir, until=3)
        self.assertEqual(watch_reach(self.run_dir, "/training/published", 2), 2)
        del retained
        host.train(self.run_dir, until=3)

    def test_backward_reads_snapshot(self):
        # Perturb only the snapshot to verify that unpack actually uses it.
        x = torch.tensor([2.0], requires_grad=True)
        layout = {"saved.0": torch.empty_like(x)}
        with saved_tensors(layout):
            loss = x.square().sum()
            layout["saved.0"].fill_(3.0)
            loss.backward()
        self.assertEqual(x.item(), 2.0)
        self.assertEqual(x.grad.item(), 6.0)

    def test_saved_layout_and_lifetime(self):
        x = torch.randn(2, 3, requires_grad=True)
        layout = {}
        with saved_tensors(layout, planning=True):
            x.t().square().sum().backward()
        x.grad = None
        with saved_tensors(layout):
            loss = x.t().square().sum()
            self.assertTrue(torch.equal(layout["saved.0"], x.t()))
            loss.backward(retain_graph=True)
        self.assertTrue(torch.equal(x.grad, x * 2))
        with self.assertRaisesRegex(RuntimeError, "outlived"):
            loss.backward()
        with self.assertRaisesRegex(ValueError, "unused"):
            with saved_tensors(layout):
                pass
        with self.assertRaisesRegex(ValueError, "saved.0"):
            with saved_tensors(layout):
                x.square()
        with self.assertRaisesRegex(ValueError, "unexpected"):
            with saved_tensors({}):
                x.square()


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("CPU", torch.backends.cpu.get_cpu_capability(), "PyTorch", torch.__version__, flush=True)
    unittest.main(verbosity=2)
