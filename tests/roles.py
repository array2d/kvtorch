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
                root, _, rest = name.partition(".")
                if root == "tutorial" and (core or rest.split(".")[0] != "common"):
                    raise AssertionError(f"{file}:{node.lineno} imports {name}")
                if core and root in ("numpy", "torchvision"):
                    raise AssertionError(f"{file}:{node.lineno} needs a tutorial dependency")


def check_all():
    entries = sorted((ROOT / "tutorial").glob("*/*/__main__.py"))
    with tempfile.TemporaryDirectory() as tmp:
        sandbox = Path(tmp)
        for name in ("kvtorch", "kvspace", "deepx_heap_cuda"):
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
        common = ROOT / "tutorial/common"
        check_imports(common)
        shutil.copytree(common, sandbox / "tutorial/common")
        # No numbered example is on sys.path. Each role gets a fresh process.
        for entry in entries:
            check_imports(entry.parent)
            with tempfile.TemporaryDirectory(dir=sandbox) as isolated:
                shutil.copytree(entry.parent, Path(isolated) / "role")
                subprocess.run([sys.executable, "-I", "-B", "-c",
                                "import sys, runpy; sys.path.insert(0, sys.argv[1]); "
                                "runpy.run_path('role', run_name='isolated_role')", sandbox],
                               cwd=isolated, check=True, timeout=60)
        print(f"PASS isolated imports for {len(entries)} roles")
        env = dict(os.environ, PYTHONPATH=str(sandbox))
        for role, args in (("training", ["init", "--trace"]), ("training", ["train", "--until", "3"]),
                           ("reader", ["saved.0"]), ("training", ["train"]), ("reader", ["step"])):
            with tempfile.TemporaryDirectory(dir=sandbox) as isolated:
                shutil.copytree(ROOT / "tutorial/10-host" / role, Path(isolated) / "role")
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
