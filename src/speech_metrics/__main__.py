"""JSON interface for individual files and JSONL manifests."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

from .prosody import METRICS, compare_features, extract


def emit(data):
    print(json.dumps(data, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(prog="speech-metrics")
    commands = parser.add_subparsers(dest="command", required=True)
    pair = commands.add_parser("prosody", help="Compare one same-text pair")
    pair.add_argument("reference", type=Path)
    pair.add_argument("candidate", type=Path)
    batch = commands.add_parser("batch", help="Compare a JSONL manifest")
    batch.add_argument("manifest", type=Path)
    commands.add_parser("list", help="Print metric directions and units")
    args = parser.parse_args()
    if args.command == "list":
        emit({k: {"direction": direction, "unit": unit}
              for k, (direction, unit) in METRICS.items()})
        return 0

    features = lru_cache(maxsize=16)(extract)

    def score(a, b):
        return compare_features(features(a), features(b))

    if args.command == "prosody":
        try:
            emit(score(args.reference, args.candidate))
            return 0
        except (OSError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))

    root = args.manifest.parent
    failed = False
    try:
        with args.manifest.open(encoding="utf-8-sig") as stream:
            for n, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                item = {"line": n}
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("Expected an object")
                    item["id"] = row.get("id", n)
                    metrics = score(root / row["reference"], root / row["candidate"])
                    emit({**item, "metrics": metrics})
                except (KeyError, TypeError, OSError, RuntimeError, ValueError) as exc:
                    failed = True
                    emit({**item, "error": str(exc)})
    except (OSError, UnicodeError) as exc:
        parser.error(str(exc))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
