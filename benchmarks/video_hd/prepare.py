"""Prepare native 1080p and UHD H.264 packets from two Xiph-hosted Netflix excerpts."""

import hashlib
import sys
from fractions import Fraction
from pathlib import Path
from urllib.request import urlretrieve

import av
import numpy as np

SOURCES = {
    "DrivingPOV": "e431acc1393c628e593d31fbcee38ba7ad02f4adbb0d4c35ae8a11e891cbbebf",
    "Aerial": "077ef9e4a560945802fc3d714fc01f9868327d4db082fa6da7836aaef315a65c",
}


def label(image, clip, scale):
    h, w = image.height, image.width
    x = (clip * 37 % 160) * 2 * (w // 1920)
    y = (clip * 17 % 90) * 2 * (w // 1920)
    yy, xx = np.ogrid[:180, :320]
    xx, yy = x + xx * scale + scale // 2, y + yy * scale + scale // 2
    planes = [
        np.frombuffer(p, dtype=np.uint8).reshape(-1, p.line_size) for p in image.planes
    ]
    a = 298 * (planes[0][yy, xx].astype(np.int32) - 16)
    u = planes[1][yy // 2, xx // 2].astype(np.int32) - 128
    v = planes[2][yy // 2, xx // 2].astype(np.int32) - 128
    r, g, b = [
        np.clip((t + 128) >> 8, 0, 255)
        for t in (a + 409 * v, a - 100 * u - 208 * v, a + 516 * u)
    ]
    return ((77 * r + 150 * g + 29 * b + 128) >> 8).astype(np.uint8)


def prepare(root, height):
    packets = bytearray()
    offsets = [0]
    targets = {n: np.empty((450, 180, 320), np.uint8) for n in (32, 64)}
    for scene, (name, digest) in enumerate(SOURCES.items()):
        path = root / (name + ".webm")
        if not path.exists():
            urlretrieve(
                f"https://media.xiph.org/video/derf/webm/Netflix_{name}_4096x2160_60fps_10bit_420.webm",
                path,
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(path)
        codec = av.CodecContext.create("libx264", "w")
        codec.width, codec.height, codec.pix_fmt = height * 16 // 9, height, "yuv420p"
        codec.time_base = Fraction(1, 60)
        codec.thread_count = 4
        codec.options = {
            "preset": "veryfast",
            "crf": "23",
            "tune": "zerolatency",
            "x264-params": "keyint=32:min-keyint=32:scenecut=0:bframes=0:repeat-headers=1:annexb=1",
        }
        with av.open(str(path)) as stream:
            video = stream.streams.video[0]
            video.thread_type = "AUTO"
            video.thread_count = 6
            for i, frame in enumerate(stream.decode(video=0)):
                image = frame.reformat(
                    width=codec.width, height=height, format="yuv420p"
                )
                image.pts = i
                image.time_base = codec.time_base
                image.pict_type = 0
                for n in targets:
                    if i % n == n // 2:
                        for clip in range(
                            (375 if scene else 0) + i // n,
                            450 if scene else 375,
                            320 // n,
                        ):
                            targets[n][clip] = label(image, clip, 5 * height // 1080)
                (packet,) = codec.encode(image)
                assert packet.is_keyframe == (i % 32 == 0)
                packets.extend(bytes(packet))
                offsets.append(len(packets))
                if i == 319:
                    break
            if i != 319 or codec.encode(None):
                raise ValueError("short source")
        print(name, height, len(packets), flush=True)
    for n, target in targets.items():
        dest = root / f"native-hd-{height}-{n}"
        dest.mkdir()
        digest = hashlib.sha256()
        for key, array in zip(
            ("packets", "offsets", "target"),
            (np.frombuffer(packets, np.uint8), np.array(offsets, np.int64), target),
        ):
            np.save(dest / key, array)
            digest.update(array)
        print(dest, digest.hexdigest(), flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), int(sys.argv[2]))
