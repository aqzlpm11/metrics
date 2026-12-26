"""Check the 44 original pairs against acoustic.json in the unpacked lab."""

import json
from pathlib import Path
import sys

import numpy as np

from speech_metrics import METRICS, compare_features, extract

COLUMNS = {
    "f0_centered_rmse": "F0 centered", "pitch_range_diff": "Range",
    "delta_f0_w1": "dF0 W1", "f0_dtw": "F0 DTW", "f0_pearson": "F0 r",
    "f0_ccc": "CCC", "joint_dtw": "Joint DTW", "f0_rmse": "F0 RMSE",
}


def verify(root):
    expected = json.loads((root / "acoustic.json").read_text(encoding="utf-8"))
    clips = {p.stem: extract(p) for p in (root / "audio").glob("*.wav")}
    ids = {f"{i}_{j}" for i in range(4) for j in range(1, 12)}
    if set(expected) != ids or set(METRICS) != set(COLUMNS):
        raise ValueError("Unexpected lab pairs or metrics")
    errors = []
    for key in sorted(ids):
        values = compare_features(clips[key.split("_")[0] + "_0"], clips[key])
        actual = [values[m] for m in COLUMNS]
        target = [expected[key][column] for column in COLUMNS.values()]
        np.testing.assert_allclose(actual, target, rtol=0, atol=1e-6, err_msg=key)
        errors.extend(np.abs(np.subtract(actual, target)))
    print(f"OK: {len(ids)} pairs, {len(errors)} values, max abs error {max(errors):.3g}")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
