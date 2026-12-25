"""Optional HD stress test. PyAV owns the decoder and supplies plane pointers."""

import ctypes as C
import os

import av
import torch
from loader import Clips


class HighResolution(Clips):
    def __init__(self, root, ids, device, cfg):
        super().__init__(root, ids, device)
        self.height, self.length = cfg["source_height"], cfg["source_frames"]
        if self.height not in (1080, 2160) or self.length not in (32, 64):
            raise ValueError("invalid HD profile")

    def open(self):
        super().open()
        self.pack = C.CDLL(os.environ["HD_DECODER_LIBRARY"]).pack
        ptr, num = C.c_void_p, C.c_int
        self.pack.argtypes = [ptr, num, num, ptr, num, ptr, num, ptr]
        self.pack.restype = num
        if len(self.offsets) != 641:
            raise ValueError("unexpected HD cache")

    def __getitem__(self, index):
        if self.codec is None:
            self.open()
        row = self.ids[index]
        output = torch.empty(
            (len(row), 9, 180, 320), dtype=torch.uint8, device=self.device
        )
        gpu = output.is_cuda
        for dst, clip in zip(output, row):
            start = (320 if clip >= 375 else 0) + (
                clip % 375 % (320 // self.length)
            ) * self.length
            for t in range(self.length):
                i = start + t
                packet = self.packets[self.offsets[i] : self.offsets[i + 1]]
                (frame,) = self.codec.decode(av.Packet(packet))
                if t % (self.length // 8):
                    continue
                if (
                    frame.height != self.height
                    or frame.width != self.height * 16 // 9
                    or frame.format.name != ("cuda" if gpu else "yuv420p")
                ):
                    raise ValueError("unexpected format")
                y, u, *v = frame.planes
                if self.pack(
                    dst[t // (self.length // 8)].data_ptr(),
                    clip,
                    self.height,
                    y.buffer_ptr,
                    y.line_size,
                    u.buffer_ptr,
                    u.line_size,
                    None if gpu else v[0].buffer_ptr,
                ):
                    raise RuntimeError("crop failed")
            dst[8].copy_(self.labels[clip])
        if gpu:
            torch.cuda.current_stream().synchronize()
        return index, output
