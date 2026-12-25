"""Copy the prepared arrays once into the pod-local KVSpace cache for tutorial 17."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

from kvtorch.config import write_config
from kvtorch.kvspace import connect
from kvtorch.kvtorch import write_tensor

for directory in sys.argv[1:]:
    src = Path(directory)
    dest = src.with_name(src.name.removeprefix("native-"))
    if dest.exists():
        raise FileExistsError(dest)
    with connect(dest, create=True) as space:
        digest = hashlib.sha256()
        for key in ("packets", "offsets", "target"):
            data = np.load(src / (key + ".npy"))
            digest.update(data)
            write_tensor(space, "/video/" + key, torch.from_numpy(data))
        write_config(space, "/metadata/", {"sha256": digest.hexdigest()})
        print(dest, digest.hexdigest())
