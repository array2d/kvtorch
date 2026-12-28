"""Keep the core independent and isolate each role with only its allowed libraries."""

import ast
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_imports(role, *, core=False):
    local = {p.stem for p in role.iterdir() if p.is_dir() or p.suffix == ".py"}
    libraries = {"kvtorch", "kvlangxvalue", "kvspace", "deepx_heap_cuda", "torch"}
    if not core:
        libraries.update({"numpy", "torchvision"})
        if role.parent.name in ("16-video-python", "17-video-cpp"):
            libraries.add("av")
        if role.parent.name == "18-jepa-wm":
            libraries.update({"app", "src", "evals"})
    allowed = sys.stdlib_module_names | local | libraries
    for file in role.rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    if node.level > len(file.relative_to(role).parts):
                        raise AssertionError(f"{file}:{node.lineno} imports outside role")
                    continue
                modules = [node.module]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            for name in modules:
                root = name.partition(".")[0]
                if root == "tutorial" or root not in allowed:
                    raise AssertionError(f"{file}:{node.lineno} imports {name}")


def check_all():
    for example in (ROOT / "tutorial").iterdir():
        if example.is_dir() and example.name != "__pycache__":
            assert not example.is_symlink() and example.name.split("-")[0].isdigit(), example
            if (example / "main.py").is_file():
                assert list(example.rglob("*.py")) == [example / "main.py"], example
                check_imports(example)
                continue
            for source in example.rglob("*.py"):
                if source == example / "__init__.py" and not source.read_text().strip():
                    continue
                role = example / source.relative_to(example).parts[0]
                assert (role / "__main__.py").is_file(), source
            if example.name == "0-quickstart":
                roles = {p.name for p in example.iterdir() if p.is_dir() and p.name != "__pycache__"}
                assert roles == {"training", "reader"}, roles
                for role in roles:
                    assert (example / role / "__main__.py").is_file()
                continue
            required = ["control", "coordinator", "launch", "training"]
            if example.name != "14-integrated":
                required.append("checkpoint")
            for role in required:
                assert (example / role / "__main__.py").is_file(), (example, role)
    entries = sorted((ROOT / "tutorial").glob("*/*/__main__.py"))
    with tempfile.TemporaryDirectory() as tmp:
        sandbox = Path(tmp)
        for name in ("kvtorch", "kvlangxvalue", "kvspace", "deepx_heap_cuda"):
            source, = importlib.util.find_spec(name).submodule_search_locations
            shutil.copytree(source, sandbox / name)
        check_imports(sandbox / "kvtorch", core=True)
        subprocess.run([sys.executable, "-I", "-B", "-c",
                        "import importlib, pathlib, sys; sys.path.insert(0, sys.argv[1]); "
                        "sys.modules['tutorial'] = None; "
                        "[importlib.import_module('kvtorch.' + p.stem) "
                        "for p in pathlib.Path('kvtorch').glob('*.py')]", sandbox],
                       cwd=sandbox, check=True, timeout=60)
        print("PASS standalone core imports without any tutorial code")
        # No numbered example is on sys.path. Each role gets a fresh process.
        for entry in entries:
            assert not any(p.is_symlink() for p in [entry.parent, *entry.parent.rglob("*")])
            check_imports(entry.parent)
            with tempfile.TemporaryDirectory(dir=sandbox) as isolated:
                shutil.copytree(entry.parent, Path(isolated) / "role")
                subprocess.run([sys.executable, "-I", "-B", "-c",
                                "import sys, runpy; sys.path.insert(0, sys.argv[1]); "
                                "sys.modules['tutorial'] = None; runpy.run_path('role', run_name='isolated_role')", sandbox],
                               cwd=isolated, check=True, timeout=60)
        print(f"PASS isolated imports for {len(entries)} roles")
        env = dict(os.environ, PYTHONPATH=str(sandbox))
        for role, args in (("training", ["init", "--trace"]), ("training", ["train", "--until", "3"]),
                           ("reader", ["saved.0"]), ("training", ["train"]), ("reader", ["step"])):
            with tempfile.TemporaryDirectory(dir=sandbox) as isolated:
                shutil.copytree(ROOT / "tutorial/0-quickstart" / role, Path(isolated) / "role")
                result = subprocess.run([sys.executable, "role", sandbox / "run", *args], env=env,
                                        cwd=isolated, text=True, capture_output=True, timeout=60)
                if result.returncode:
                    raise AssertionError(result.stderr)
                if role == "reader":
                    step = 3 if args == ["saved.0"] else 8
                    assert f"published {step} " in result.stdout and args[0] in result.stdout
        print("PASS separate CPU training and reader repositories")


if __name__ == "__main__":
    check_all()
