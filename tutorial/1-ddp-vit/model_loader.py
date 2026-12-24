import importlib.util
from pathlib import Path


def load_model_builder():
    path = Path(__file__).resolve().parent / "vision_transformer" / "model.py"
    spec = importlib.util.spec_from_file_location("vision_transformer_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_model
