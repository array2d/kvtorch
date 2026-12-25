"""Build an immutable, packet-indexed H.264 training set from Xiph WebM clips."""

import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

import torch

from kvtorch.config import write_config
from kvtorch.kvspace import connect
from kvtorch.kvtorch import write_tensor

SOURCES = {
    "FourPeople": "1e4a5df7e67ae985370321cc2c91b8595f7e3433ad8ee1e84da7a26ff5254deb",
    "Johnny": "58e58fb9d7f980b241123b04146058b12f386f59a6a56db6f293199824772ace",
    "KristenAndSara": "7d32a6d6864804b986832272ed570a2e4b43552d5958fc1f614d1e7e0fbd2436",
    "vidyo1": "a090e17dd2c781f16604b2a56989482db05249dd1ac92d36ec0050ea516e36c3",
    "vidyo3": "3257e93c21e91abc7b6a5b58e59d89d9fccfa14d98dd15dfb4a1dd07b7e3c70e",
    "vidyo4": "f27f1b8f5b817a98669b812376b9c08d987f5e7404fc4bab7b0ae27d60db8393",
}


def source(folder, name, sha):
    path = folder / (name + ".webm")
    if not path.exists():
        suffix = "720p_60fps" if name.startswith("vidyo") else "1280x720_60"
        url = f"https://media.xiph.org/video/derf/webm/{name}_{suffix}.webm"
        with urlopen(url, timeout=180) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(url)
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"bad source digest: {path}")
    return path


def prepare():
    import av

    data = Path(os.environ["KVTORCH_DATA"])
    folder = data / "video"
    folder.mkdir(parents=True, exist_ok=True)
    dest = data / "xiph-v1"
    if dest.exists():
        raise FileExistsError(f"{dest} already prepared, use a fresh data root to rebuild")
    stream = bytearray()
    offsets = [0]
    targets = []
    for name, sha in SOURCES.items():
        path = source(folder, name, sha)
        # Closed GOPs with repeated headers permit independent random access.
        codec = av.CodecContext.create("libx264", "w")
        codec.width, codec.height, codec.pix_fmt = 320, 180, "yuv420p"
        codec.thread_count = 1
        codec.options = {
            "preset": "veryfast",
            "crf": "39",
            "tune": "zerolatency",
            "x264-params": "keyint=8:min-keyint=8:scenecut=0:bframes=0:repeat-headers=1:annexb=1",
        }
        from fractions import Fraction

        codec.time_base = Fraction(1, 60)
        count = 0
        with av.open(str(path)) as movie:
            for frame in movie.decode(video=0):
                image = frame.reformat(width=320, height=180, format="yuv420p")
                image.pts = count
                image.time_base = codec.time_base
                image.pict_type = 0
                if count % 8 == 4:
                    targets.append(image.to_ndarray()[:180].copy())
                (packet,) = codec.encode(image)
                if packet.is_keyframe != (count % 8 == 0):
                    raise RuntimeError("unexpected GOP")
                stream.extend(bytes(packet))
                offsets.append(len(stream))
                count += 1
                if count == 600:
                    break
        if count != 600 or codec.encode(None):
            raise ValueError(f"expected 600 frames in {path}, got {count}")
        print(name, count, len(stream), flush=True)
    import numpy as np

    labels = np.stack(targets)
    index = torch.tensor(offsets, dtype=torch.int64)
    digest = hashlib.sha256(stream)
    digest.update(index.numpy())
    digest.update(labels)
    with tempfile.TemporaryDirectory(dir=data) as tmp:
        cache = Path(tmp) / "cache"
        with connect(cache, create=True) as space:
            write_config(
                space, "/metadata/", dict(sources=SOURCES, sha256=digest.hexdigest(), codec="h264", crf=39)
            )
            write_tensor(space, "/video/packets", torch.frombuffer(stream, dtype=torch.uint8))
            write_tensor(space, "/video/offsets", index)
            write_tensor(space, "/video/target", torch.from_numpy(labels))
        cache.rename(dest)
    print("cache", dest, digest.hexdigest())


if __name__ == "__main__":
    prepare()
