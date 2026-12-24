#!/usr/bin/env python3
"""Measure region capture straight into the encoder, no resizing."""
import subprocess
import time

import dxcam

SECONDS = 5.0
W, H = 3840, 2160
cam = dxcam.create(output_idx=0, output_color="BGRA")


def centred(w, h):
    x, y = (W - w) // 2, (H - h) // 2
    return (x, y, x + w, y + h)


def ffmpeg_null(w, h):
    return subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{w}x{h}", "-r", "60", "-i", "-",
         "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-f", "null", "-"],
        stdin=subprocess.PIPE,
    )


def bench(w, h, label):
    region = centred(w, h)
    proc = ffmpeg_null(w, h)
    for _ in range(20):
        cam.grab(region=region)

    frames = 0
    start = time.perf_counter()
    while time.perf_counter() - start < SECONDS:
        frame = cam.grab(region=region)
        if frame is None:
            continue
        proc.stdin.write(frame.tobytes())
        frames += 1
    fps = frames / SECONDS
    proc.stdin.close()
    proc.wait()
    print(f"{label:26s} {fps:5.1f} fps")
    time.sleep(0.5)


bench(1920, 1080, "1080p region + encode")
bench(2560, 1440, "1440p region + encode")