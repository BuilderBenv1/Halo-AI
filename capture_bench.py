#!/usr/bin/env python3
"""Measure dxcam grab rate at several capture regions."""
import time

import dxcam

W, H = 3840, 2160


def bench(label, region, seconds=5.0):
    cam = dxcam.create(output_idx=0)
    if cam is None:
        print("no camera")
        return
    end = time.perf_counter() + 1.0
    while time.perf_counter() < end:
        cam.grab(region=region)
    frames = 0
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if cam.grab(region=region) is not None:
            frames += 1
    print(f"{label:22s} {frames / seconds:5.1f} fps")
    del cam
    time.sleep(0.5)


def centred(w, h):
    x = (W - w) // 2
    y = (H - h) // 2
    return (x, y, x + w, y + h)


bench("full 3840x2160", (0, 0, W, H))
bench("2560x1440 centre", centred(2560, 1440))
bench("1920x1080 centre", centred(1920, 1080))
bench("1280x720 centre", centred(1280, 720))