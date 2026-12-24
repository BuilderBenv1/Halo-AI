#!/usr/bin/env python3
"""Sample dataset over the parquet index plus the JPEG frame cache.

Each sample carries a short stack of preceding frames so the model can see
motion. History never crosses a session boundary. With ablate=True the frames
are replaced by flat grey, leaving only the action prior. max_age_ms drops
samples whose nearest frame is staler than the threshold; aim_only keeps only
samples where the right stick was actually moving.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

STICK_SCALE = 32768.0
TRIGGER_SCALE = 255.0
BUTTONS = ["dup", "ddown", "dleft", "dright", "start", "back",
           "lthumb", "rthumb", "lb", "rb", "a", "b", "x", "y"]


def load_index(dataset_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(dataset_dir, "*.parquet")))
    if not files:
        raise SystemExit(f"no parquet files in {dataset_dir}")
    parts = []
    for f in files:
        d = pd.read_parquet(f)
        if d.empty:
            continue
        d["session"] = os.path.basename(f)[: -len(".parquet")]
        parts.append(d)
    if not parts:
        raise SystemExit(f"every parquet in {dataset_dir} is empty")
    df = pd.concat(parts, ignore_index=True)
    return df.sort_values(["session", "sample_t_ns"], kind="stable").reset_index(drop=True)


class HaloSamples(Dataset):
    def __init__(self, dataset_dir: str, frames_dir: str,
                 size=(180, 320), stack: int = 4, ablate: bool = False,
                 max_age_ms: float = 0.0, aim_only: float = 0.0):
        self.df = load_index(dataset_dir)
        self.frames_dir = frames_dir
        self.w, self.h = size[1], size[0]
        self.stack = max(1, int(stack))
        self.ablate = ablate

        if max_age_ms:
            before = len(self.df)
            self.df = self.df[self.df["frame_age_ms"] <= max_age_ms].reset_index(drop=True)
            print(f"frame age filter <= {max_age_ms:g} ms: {before} -> {len(self.df)} samples")

        if aim_only:
            mag = (self.df["rx"].abs() + self.df["ry"].abs()) / STICK_SCALE
            before = len(self.df)
            self.df = self.df[mag >= aim_only].reset_index(drop=True)
            print(f"aim filter >= {aim_only:g}: {before} -> {len(self.df)} samples")

        if self.df.empty:
            raise SystemExit("no samples left after filtering")

        mean = torch.tensor([0.45, 0.45, 0.45]).view(3, 1, 1)
        std = torch.tensor([0.225, 0.225, 0.225]).view(3, 1, 1)
        self.mean = mean.repeat(self.stack, 1, 1)
        self.std = std.repeat(self.stack, 1, 1)

        pos = np.arange(len(self.df))
        grp = self.df.groupby("session", sort=False).cumcount().to_numpy()
        start = pos - grp
        self.hist = np.stack(
            [np.maximum(pos - j, start) for j in range(self.stack)], axis=1
        )

    def __len__(self) -> int:
        return len(self.df)

    def frame_path(self, i: int) -> str:
        row = self.df.iloc[i]
        return os.path.join(self.frames_dir, row["session"],
                            f"{int(row['frame_index']):07d}.jpg")

    def _load(self, i: int) -> torch.Tensor:
        path = self.frame_path(i)
        if not os.path.exists(path):
            raise SystemExit(f"missing frame {path} — run extract.py")
        with Image.open(path) as src:
            img = src.convert("RGB").resize((self.w, self.h), Image.Resampling.BILINEAR)
            arr = np.asarray(img, dtype=np.float32).copy()
        return torch.from_numpy(arr / 255.0).permute(2, 0, 1)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        if self.ablate:
            x = torch.full((3 * self.stack, self.h, self.w), 0.5)
        else:
            x = torch.cat([self._load(int(j)) for j in self.hist[i]], dim=0)
        x = (x - self.mean) / self.std

        sticks = torch.tensor(
            [row["lx"], row["ly"], row["rx"], row["ry"]], dtype=torch.float32
        ).div(STICK_SCALE).clamp(-1.0, 1.0)
        triggers = torch.tensor(
            [row["lt"], row["rt"]], dtype=torch.float32
        ).div(TRIGGER_SCALE).clamp(0.0, 1.0)
        buttons = torch.tensor([row[b] for b in BUTTONS], dtype=torch.float32)
        return x, sticks, triggers, buttons

    def actions(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sticks = np.clip(self.df[["lx", "ly", "rx", "ry"]].to_numpy(np.float32)
                         / STICK_SCALE, -1, 1).copy()
        triggers = np.clip(self.df[["lt", "rt"]].to_numpy(np.float32)
                           / TRIGGER_SCALE, 0, 1).copy()
        buttons = self.df[BUTTONS].to_numpy(np.float32).copy()
        return (torch.from_numpy(sticks),
                torch.from_numpy(triggers),
                torch.from_numpy(buttons))