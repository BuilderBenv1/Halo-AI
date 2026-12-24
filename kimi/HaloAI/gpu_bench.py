#!/usr/bin/env python3
"""Measure full-FOV 4K downscale on GPU, and 4K encode without resizing."""
import subprocess
import time

import dxcam
import torch
import torch.nn.functional as F

SECONDS = 5.0
cam = dxcam.create(output_idx=0, output_color="BGRA")
dev = "cuda" if torch.cuda.is_available() else "cpu"


def ffmpeg_null(w, h):
    return subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{w}x{h}", "-r", "60", "-i", "-",
         "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-f", "null", "-"],
        stdin=subprocess.PIPE,
    )


def bench_gpu(label, out_w, out_h):
    proc = ffmpeg_null(out_w, out_h)
    for _ in range(15):
        cam.grab()

    frames = 0
    start = time.perf_counter()
    while time.perf_counter() - start < SECONDS:
        frame = cam.grab()
        if frame is None:
            continue
        t = torch.from_numpy(frame).to(dev, non_blocking=True)
        t = t.permute(2, 0, 1).unsqueeze(0).float()
        small = F.interpolate(t, size=(out_h, out_w), mode="bilinear", align_corners=False)
        out = small[0].permute(1, 2, 0).to(torch.uint8).cpu().numpy()
        proc.stdin.write(out.tobytes())
        frames += 1
    fps = frames / SECONDS
    proc.stdin.close()
    proc.wait()
    print(f"{label:34s} {fps:5.1f} fps")
    time.sleep(0.5)


def bench_native(label, w, h):
    proc = ffmpeg_null(w, h)
    for _ in range(15):
        cam.grab()

    frames = 0
    start = time.perf_counter()
    while time.perf_counter() - start < SECONDS:
        frame = cam.grab()
        if frame is None:
            continue
        proc.stdin.write(frame.tobytes())
        frames += 1
    fps = frames / SECONDS
    proc.stdin.close()
    proc.wait()
    print(f"{label:34s} {fps:5.1f} fps")
    time.sleep(0.5)


bench_gpu("4K -> 1080p gpu, full FOV", 1920, 1080)
bench_native("4K native, full FOV", 3840, 2160)