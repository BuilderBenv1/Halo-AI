#!/usr/bin/env python3
"""Small CNN with split regression, trigger and button heads."""
from __future__ import annotations

import torch
import torch.nn as nn

N_BUTTONS = 14


class Block(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class HaloNet(nn.Module):
    def __init__(self, in_ch: int = 12, width: int = 32, depth: int = 5):
        super().__init__()
        chans = [in_ch] + [min(width * 2 ** i, 384) for i in range(depth)]
        self.trunk = nn.Sequential(*[Block(chans[i], chans[i + 1]) for i in range(depth)])
        self.pool = nn.AdaptiveAvgPool2d((6, 6))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(chans[-1] * 36, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        self.sticks = nn.Linear(512, 4)
        self.triggers = nn.Linear(512, 2)
        self.buttons = nn.Linear(512, N_BUTTONS)

    def forward(self, x):
        h = self.head(self.pool(self.trunk(x)))
        return torch.tanh(self.sticks(h)), self.triggers(h), self.buttons(h)