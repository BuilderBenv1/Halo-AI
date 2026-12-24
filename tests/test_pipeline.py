from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset import HaloSamples  # noqa: E402
from recorder import ARM_KEYS, MARK_KEYS, QUIT_KEYS  # noqa: E402


class SamplerTests(unittest.TestCase):
    def make_session(self, root: Path, anchor: int) -> Path:
        sess = root / "session"
        sess.mkdir()
        t = np.arange(0, 31, dtype=np.int64) * 1_000_000_000
        pd.DataFrame({"t_ns": t, "frame_index": np.arange(len(t))}).to_parquet(
            sess / "frames.parquet", index=False
        )
        zeros = np.zeros(len(t), dtype=np.int32)
        pd.DataFrame({
            "t_ns": t, "buttons": zeros, "lx": zeros, "ly": zeros,
            "rx": zeros, "ry": zeros, "lt": zeros, "rt": zeros,
        }).to_parquet(sess / "pad.parquet", index=False)
        (sess / "meta.json").write_text(json.dumps({
            "started_epoch_ns": anchor, "match_id": "match-a"
        }))
        (sess / "trim.json").write_text(json.dumps([[0, 30_000_000_000]]))
        return sess

    def make_matches(self, root: Path, anchor: int) -> Path:
        path = root / "matches.csv"
        pd.DataFrame([
            {
                "match_id": "match-a",
                "start_utc": pd.Timestamp(anchor + 2_000_000_000, unit="ns", tz="UTC"),
                "end_utc": pd.Timestamp(anchor + 8_000_000_000, unit="ns", tz="UTC"),
                "outcome_label": "win", "playlist_name": "A",
            },
            {
                "match_id": "match-b",
                "start_utc": pd.Timestamp(anchor + 12_000_000_000, unit="ns", tz="UTC"),
                "end_utc": pd.Timestamp(anchor + 18_000_000_000, unit="ns", tz="UTC"),
                "outcome_label": "loss", "playlist_name": "B",
            },
        ]).to_csv(path, index=False)
        return path

    def test_samples_use_exact_epoch_and_per_match_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            anchor = 1_700_000_000_000_000_000
            sess = self.make_session(root, anchor)
            matches = self.make_matches(root, anchor)
            dataset = root / "dataset"
            result = subprocess.run(
                [sys.executable, str(ROOT / "sampler.py"), str(sess),
                 "--matches", str(matches), "--hz", "1", "--dataset", str(dataset)],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            df = pd.read_parquet(dataset / "session.parquet")
            self.assertEqual(len(df), 12)
            self.assertEqual(df["sample_t_ns"].min(), 2_000_000_000)
            self.assertEqual(df["sample_t_ns"].max(), 17_000_000_000)
            self.assertEqual(set(df["match_id"]), {"match-a", "match-b"})
            by_id = df.groupby("match_id")["sample_t_ns"].agg(["min", "max", "count"])
            self.assertEqual(by_id.loc["match-a", "min"], 2_000_000_000)
            self.assertEqual(by_id.loc["match-a", "max"], 7_000_000_000)
            self.assertEqual(by_id.loc["match-b", "min"], 12_000_000_000)
            self.assertEqual(by_id.loc["match-b", "max"], 17_000_000_000)

    def test_drop_idle_preserves_per_row_label_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            anchor = 1_700_000_000_000_000_000
            sess = self.make_session(root, anchor)
            pad = pd.read_parquet(sess / "pad.parquet")
            pad.loc[pad["t_ns"] >= 12_000_000_000, "rx"] = 1000
            pad.to_parquet(sess / "pad.parquet", index=False)
            matches = self.make_matches(root, anchor)
            result = subprocess.run(
                [sys.executable, str(ROOT / "sampler.py"), str(sess),
                 "--matches", str(matches), "--hz", "1", "--drop-idle",
                 "--dataset", str(root / "dataset")],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            df = pd.read_parquet(root / "dataset" / "session.parquet")
            self.assertEqual(set(df["match_id"]), {"match-b"})
            self.assertTrue((df["playlist_name"] == "B").all())

    def test_non_overlapping_labels_fall_back_to_unclipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            anchor = 1_700_000_000_000_000_000
            sess = self.make_session(root, anchor)
            matches = self.make_matches(root, anchor + 100_000_000_000)
            result = subprocess.run(
                [sys.executable, str(ROOT / "sampler.py"), str(sess),
                 "--matches", str(matches), "--dataset", str(root / "dataset")],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("sampling unclipped", result.stdout)
            df = pd.read_parquet(root / "dataset" / "session.parquet")
            self.assertGreater(len(df), 0)
            self.assertEqual(set(df["match_id"]), {"match-a"})


class JoinTests(unittest.TestCase):
    def test_multi_match_session_keeps_all_match_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sess = root / "session"
            sess.mkdir()
            anchor = 1_700_000_000_000_000_000
            (sess / "meta.json").write_text(json.dumps({
                "started_epoch_ns": anchor,
                "ended_epoch_ns": anchor + 130_000_000_000,
            }))
            matches = root / "matches.csv"
            pd.DataFrame([
                {"match_id": "match-a", "playlist_name": "A", "map_name": "Map",
                 "outcome_label": "win",
                 "start_utc": pd.Timestamp(anchor + 2_000_000_000, unit="ns", tz="UTC"),
                 "end_utc": pd.Timestamp(anchor + 60_000_000_000, unit="ns", tz="UTC")},
                {"match_id": "match-b", "playlist_name": "B", "map_name": "Map",
                 "outcome_label": "loss",
                 "start_utc": pd.Timestamp(anchor + 70_000_000_000, unit="ns", tz="UTC"),
                 "end_utc": pd.Timestamp(anchor + 120_000_000_000, unit="ns", tz="UTC")},
            ]).to_csv(matches, index=False)
            result = subprocess.run(
                [sys.executable, str(ROOT / "join.py"), str(root), "--csv", str(matches)],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            meta = json.loads((sess / "meta.json").read_text())
            self.assertEqual(meta["match_id"], "match-a")
            self.assertEqual(meta["match_ids"], ["match-a", "match-b"])


class DatasetTests(unittest.TestCase):
    def test_history_never_crosses_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            frames = root / "frames"
            data.mkdir()
            for session in ("session-a", "session-b"):
                (frames / session).mkdir(parents=True)
                for i in range(2):
                    Image.new("RGB", (16, 16), (i * 20, 0, 0)).save(
                        frames / session / f"{i:07d}.jpg"
                    )
                pd.DataFrame({
                    "sample_t_ns": [i * 100_000_000 for i in range(2)],
                    "match_id": [session] * 2,
                    "frame_index": [0, 1], "frame_age_ms": [0.0, 0.0],
                    "lx": [0, 1], "ly": [0, 0], "rx": [0, 0], "ry": [0, 0],
                    "lt": [0, 0], "rt": [0, 0], "buttons": [0, 0],
                    "dup": [0, 0], "ddown": [0, 0], "dleft": [0, 0],
                    "dright": [0, 0], "start": [0, 0], "back": [0, 0],
                    "lthumb": [0, 0], "rthumb": [0, 0], "lb": [0, 0],
                    "rb": [0, 0], "a": [0, 0], "b": [0, 0],
                    "x": [0, 0], "y": [0, 0],
                }).to_parquet(data / f"{session}.parquet", index=False)
            samples = HaloSamples(str(data), str(frames), size=(18, 32), stack=4)
            self.assertEqual(samples.hist[0].tolist(), [0, 0, 0, 0])
            self.assertEqual(samples.hist[2].tolist(), [2, 2, 2, 2])
            self.assertEqual(samples[2][0].shape, (12, 18, 32))


class TrainingTests(unittest.TestCase):
    def test_one_epoch_writes_best_and_last_checkpoints(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            frames = root / "frames"
            data.mkdir()
            for match_id in ("match-a", "match-b"):
                (frames / match_id).mkdir(parents=True)
                count = 4
                for i in range(count):
                    Image.new("RGB", (320, 180), (i * 20, 0, 0)).save(
                        frames / match_id / f"{i:07d}.jpg"
                    )
                pd.DataFrame({
                    "sample_t_ns": [i * 100_000_000 for i in range(count)],
                    "match_id": [match_id] * count,
                    "frame_index": list(range(count)), "frame_age_ms": [0.0] * count,
                    "lx": [0] * count, "ly": [0] * count,
                    "rx": [1000] * count, "ry": [0] * count,
                    "lt": [0] * count, "rt": [0] * count, "buttons": [0] * count,
                    "dup": [0] * count, "ddown": [0] * count, "dleft": [0] * count,
                    "dright": [0] * count, "start": [0] * count, "back": [0] * count,
                    "lthumb": [0] * count, "rthumb": [0] * count, "lb": [0] * count,
                    "rb": [0] * count, "a": [0] * count, "b": [0] * count,
                    "x": [0] * count, "y": [0] * count,
                }).to_parquet(data / f"{match_id}.parquet", index=False)
            result = subprocess.run(
                [sys.executable, str(ROOT / "train.py"), "--dataset", str(data),
                 "--frames", str(frames), "--out", str(root / "runs"),
                 "--epochs", "1", "--batch", "4", "--workers", "0", "--stack", "1"],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            run = next((root / "runs").iterdir())
            best = torch.load(run / "fold_holdout.pt", map_location="cpu", weights_only=False)
            self.assertEqual(best["epoch"], 1)
            self.assertEqual(best["args"]["stack"], 1)
            self.assertTrue((run / "last_holdout.pt").exists())


class RecorderTests(unittest.TestCase):
    def test_documented_hotkeys(self):
        self.assertIn(0x77, ARM_KEYS)   # F8
        self.assertIn(0x76, MARK_KEYS)  # F7
        self.assertIn(0x78, QUIT_KEYS)  # F9
        self.assertNotIn(0x76, ARM_KEYS)


if __name__ == "__main__":
    unittest.main()