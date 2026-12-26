import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from speech_metrics import METRICS, aligned_f0, compare, extract
from speech_metrics.__main__ import main


class ProsodyTest(unittest.TestCase):
    def test_transposition_and_voicing(self):
        result = aligned_f0([100, 0, 120, 150], [200, 210, 240, 300])
        self.assertAlmostEqual(result["f0_centered_rmse"], 0)
        self.assertAlmostEqual(result["f0_rmse"], 12)
        self.assertAlmostEqual(result["f0_pearson"], 1, places=6)
        self.assertLess(result["f0_ccc"], 0.5)

    def test_compression(self):
        result = aligned_f0([100, 400], [100, 200])
        self.assertAlmostEqual(result["f0_centered_rmse"], 6)

    def test_invalid_f0(self):
        for a in ([100], [0, 0], [100, -1], [100, np.nan]):
            with self.assertRaises(ValueError):
                aligned_f0(a, [110, 220])

    def test_file_and_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = np.arange(24000) / 24000
            x = 0.4 * np.sin(2 * np.pi * (140 * t + 50 * t**2))
            clip = root / "tone.wav"
            sf.write(clip, np.column_stack([x, x]), 24000)
            result = compare(clip, clip)
            self.assertEqual(set(result), set(METRICS))
            for key, (direction, _) in METRICS.items():
                self.assertAlmostEqual(result[key], int(direction == "max"), places=6)
            sf.write(root / "zero.wav", x * 0, 24000)
            with self.assertRaises(ValueError):
                extract(root / "zero.wav")
            manifest = root / "pairs.jsonl"
            rows = [{"reference": "tone.wav", "candidate": c}
                    for c in ("zero.wav", "tone.wav")]
            manifest.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            out = StringIO()
            with patch("sys.argv", ["speech-metrics", "batch", str(manifest)]), redirect_stdout(out):
                self.assertEqual(main(), 1)
            first, second = map(json.loads, out.getvalue().splitlines())
            self.assertIn("error", first)
            self.assertEqual(second["metrics"], result)
