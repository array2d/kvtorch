"""One ordered batch per task. Workers own their codec and CUDA allocations."""

import hashlib
from pathlib import Path

import av
import numpy as np
import torch
from torch.utils.data import Dataset


def arrays(root):
    return tuple(
        np.load(Path(root) / (name + ".npy"), mmap_mode="c")
        for name in ("packets", "offsets", "target")
    )


def fingerprint(root):
    digest = hashlib.sha256()
    for a in arrays(root):
        digest.update(a)
    return digest.hexdigest()


class Clips(Dataset):
    def __init__(self, root, ids, device):
        self.root, self.ids, self.device = root, ids.tolist(), device
        self.codec = None

    def __len__(self):
        return len(self.ids)

    def open(self):
        packets, offsets, labels = arrays(self.root)
        self.packets = memoryview(packets)
        self.offsets = offsets.tolist()
        hw = None
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
            hw = av.codec.hwaccel.HWAccel(
                "cuda",
                device=str(self.device.index),
                is_hw_owned=True,
                allow_software_fallback=False,
                options={"primary_ctx": "0", "current_ctx": "1"},
            )
        self.labels = torch.from_numpy(labels).to(self.device)
        self.codec = av.CodecContext.create("h264", "r", hwaccel=hw)
        self.codec.thread_count = 1
        self.codec.open()

    def __getitem__(self, index):
        if self.codec is None:
            self.open()
        row = self.ids[index]
        output = torch.empty(
            (len(row), 9, 180, 320), dtype=torch.uint8, device=self.device
        )
        refs = []
        for dst, clip in zip(output, row):
            for channel in range(8):
                i = 8 * clip + channel
                packet = self.packets[self.offsets[i] : self.offsets[i + 1]]
                (frame,) = self.codec.decode(av.Packet(packet))
                plane = frame.planes[0]
                if self.device.type == "cuda":
                    if frame.format.name != "cuda":
                        raise RuntimeError("NVDEC required")
                    refs.append(frame)
                    dst[channel].copy_(
                        torch.from_dlpack(plane.__dlpack__()).view(180, 320)
                    )
                    if len(refs) == 32:
                        torch.cuda.current_stream().synchronize()
                        refs.clear()
                else:
                    dst[channel].copy_(
                        torch.frombuffer(plane, dtype=torch.uint8).view(
                            -1, plane.line_size
                        )[:180, :320]
                    )
            dst[8].copy_(self.labels[clip])
        if self.device.type == "cuda":
            torch.cuda.current_stream().synchronize()
        return index, output
