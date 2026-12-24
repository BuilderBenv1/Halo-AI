#!/usr/bin/env python3
"""Drive Halo from a trained checkpoint with a virtual Xbox pad.

F8 toggles driving, F9/F10/ESC quit. --dry-run prints predictions.
"""
from __future__ import annotations

import argparse
import collections
import ctypes
import os
import time

import dxcam
import numpy as np
import torch
from PIL import Image

from model import HaloNet

BUTTONS = ["dup", "ddown", "dleft", "dright", "start", "back",
           "lthumb", "rthumb", "lb", "rb", "a", "b", "x", "y"]
MEAN = torch.tensor([0.45, 0.45, 0.45]).view(3, 1, 1)
STD = torch.tensor([0.225, 0.225, 0.225]).view(3, 1, 1)

ARM_KEYS = (0x77, 0xAF)                      # F8, vol +
QUIT_KEYS = (0x78, 0x79, 0x1B, 0xB0)         # F9, F10, ESC, next


def down(vk: int) -> bool:
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


def any_down(keys) -> int:
    for vk in keys:
        if down(vk):
            return vk
    return 0


def grab(cam, tries: int = 40, delay: float = 0.05):
    """DXGI only delivers on change; retry briefly so a static screen seeds."""
    for _ in range(tries):
        frame = cam.grab()
        if frame is not None:
            return frame
        time.sleep(delay)
    return None


def build_pad():
    import vgamepad as vg
    b = vg.XUSB_BUTTON
    mapping = {
        "dup": b.XUSB_GAMEPAD_DPAD_UP, "ddown": b.XUSB_GAMEPAD_DPAD_DOWN,
        "dleft": b.XUSB_GAMEPAD_DPAD_LEFT, "dright": b.XUSB_GAMEPAD_DPAD_RIGHT,
        "start": b.XUSB_GAMEPAD_START, "back": b.XUSB_GAMEPAD_BACK,
        "lthumb": b.XUSB_GAMEPAD_LEFT_THUMB, "rthumb": b.XUSB_GAMEPAD_RIGHT_THUMB,
        "lb": b.XUSB_GAMEPAD_LEFT_SHOULDER, "rb": b.XUSB_GAMEPAD_RIGHT_SHOULDER,
        "a": b.XUSB_GAMEPAD_A, "b": b.XUSB_GAMEPAD_B, "x": b.XUSB_GAMEPAD_X,
        "y": b.XUSB_GAMEPAD_Y,
    }
    return vg.VX360Gamepad(), mapping


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--stack", type=int, default=None,
                    help="override checkpoint frame-stack size (normally automatic)")
    ap.add_argument("--size", type=int, nargs=2, default=[180, 320])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dump-frame", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device)
    stack = args.stack if args.stack is not None else int(ckpt.get("args", {}).get("stack", 4))
    if stack < 1:
        ap.error("--stack must be at least 1")
    model = HaloNet(in_ch=3 * stack).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    val = ckpt.get("validation") or {}
    print(f"loaded {os.path.basename(args.checkpoint)} on {device}, stack={stack}")
    if val:
        print(f"  epoch {ckpt.get('epoch')}  R {val.get('stick_mae_r', float('nan')):.3f} "
              f"(zero {val.get('zero_r', float('nan')):.3f})  "
              f"btn_f1 {val.get('btn_f1', float('nan')):.3f}")
    print("F8 toggle  F9/F10/ESC quit")

    pad, mapping = (None, {}) if args.dry_run else build_pad()
    cam = dxcam.create(output_idx=0)
    h, w = args.size
    mean = MEAN.repeat(stack, 1, 1)
    std = STD.repeat(stack, 1, 1)
    hist = collections.deque(maxlen=stack)

    dump_dir = args.dump_frame
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
    saved = 0

    driving = False
    prev_arm = prev_quit = 0
    period = 1.0 / args.hz
    nxt = time.perf_counter()
    ticks = 0

    def push(frame):
        nonlocal saved
        img = Image.fromarray(frame).resize((w, h), Image.Resampling.BILINEAR)
        if dump_dir and saved < 300:
            img.save(os.path.join(dump_dir, f"{saved:06d}.png"))
            saved += 1
        hist.append(torch.from_numpy(
            np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1))

    try:
        while True:
            arm = any_down(ARM_KEYS)
            quit_vk = any_down(QUIT_KEYS)

            if arm and not prev_arm:
                driving = not driving
                if driving:
                    seed = grab(cam)
                    if seed is None:
                        print("[driving] no frame yet — move something on screen")
                    else:
                        print("[driving]")
                        hist.clear()
                        push(seed)
                else:
                    print("[paused]")
                    hist.clear()
                    if pad:
                        pad.reset()
                        pad.update()

            if quit_vk and not prev_quit:
                print(f"[quit via 0x{quit_vk:02x}]")
                break

            prev_arm, prev_quit = arm, quit_vk

            nxt += period
            sleep = nxt - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)

            if not driving:
                continue

            frame = cam.grab()
            if frame is not None:
                push(frame)
            if not hist:
                continue
            while len(hist) < stack:
                hist.appendleft(hist[0])

            x = torch.cat(list(hist), dim=0).unsqueeze(0)
            x = ((x - mean) / std).to(device)

            with torch.no_grad():
                s, t, b = model(x)
            s = s[0].cpu().numpy()
            t = torch.sigmoid(t[0]).cpu().numpy()
            b = torch.sigmoid(b[0]).cpu().numpy()

            if args.dry_run:
                ticks += 1
                if ticks % 10 == 0:
                    print(f"L {s[0]:+.2f} {s[1]:+.2f}  R {s[2]:+.2f} {s[3]:+.2f}  "
                          f"trig {t[0]:.2f}/{t[1]:.2f}  "
                          + " ".join(n for n, v in zip(BUTTONS, b) if v > 0.5))
                continue

            pad.left_joystick(int(s[0] * 32767), int(s[1] * 32767))
            pad.right_joystick(int(s[2] * 32767), int(s[3] * 32767))
            pad.left_trigger(int(np.clip(t[0], 0, 1) * 255))
            pad.right_trigger(int(np.clip(t[1], 0, 1) * 255))
            for name, value in zip(BUTTONS, b):
                if value > 0.5:
                    pad.press_button(mapping[name])
                else:
                    pad.release_button(mapping[name])
            pad.update()
    except KeyboardInterrupt:
        print("[quit via ctrl-c]")
    finally:
        if pad:
            pad.reset()
            pad.update()
        del cam
        print("stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())