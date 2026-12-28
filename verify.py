"""Run local verification on Patram's exported JSON; no GPU/model loading here."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure local src/ modules (pipeline, rules, image_checks) are importable
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pipeline import decide_document


def read_records(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data if isinstance(data, list) else data.get("records", data.get("predictions", []))


def main():
    ap = argparse.ArgumentParser(description="Patram selective verification")
    ap.add_argument("--predictions", required=True, help="Kaggle-exported patram_predictions.json")
    ap.add_argument("--image-root", default=None, help="Local root folder containing source images")
    ap.add_argument("--output", default="verification_results.json")
    args = ap.parse_args()

    results = []
    for row in read_records(args.predictions):
        results.append(decide_document(row, image_root=args.image_root))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"records": results}, indent=2), encoding="utf-8")

    counts = {}
    for row in results:
        counts[row["status"]] = counts.get(row["status"], 0) + 1

    print(f"Processed {len(results)} records")
    print(json.dumps(counts, indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()