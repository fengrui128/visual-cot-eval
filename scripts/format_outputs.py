#!/usr/bin/env python3
"""
Convert raw VLM output files into the annotation format expected by evaluate.py.

Supports a simple jsonl format where each line is:
  {"image_id": "...", "question": "...", "model_output": "...", "ground_truth": "..."}

Detected objects must be supplied separately (see --objects-file).

Usage:
    python scripts/format_outputs.py \
        --outputs raw_outputs.jsonl \
        --objects detections.json \
        --out data/formatted.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def load_jsonl(path: str):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_detections(path: str):
    """
    Load object detections indexed by image_id.

    Expected format:
      {"image_id": {"detected_objects": [...], "image_regions": [...]}, ...}
    or a list:
      [{"image_id": "...", "detected_objects": [...], "image_regions": [...]}, ...]
    """
    with open(path) as f:
        data = json.load(f)

    if isinstance(data, list):
        return {rec["image_id"]: rec for rec in data}
    return data


def merge(outputs, detections):
    merged = []
    missing = 0
    for rec in outputs:
        iid = rec.get("image_id")
        det = detections.get(iid, {})
        if not det:
            missing += 1

        merged.append({
            "image_id": iid,
            "question": rec.get("question", ""),
            "model_output": rec.get("model_output", ""),
            "ground_truth": rec.get("ground_truth", ""),
            "detected_objects": det.get("detected_objects", []),
            "image_regions": det.get("image_regions", []),
            "model_name": rec.get("model_name", "unknown"),
        })

    if missing:
        print(f"Warning: {missing} records had no matching detections", file=sys.stderr)

    return merged


def main():
    ap = argparse.ArgumentParser(description="Format raw VLM outputs for evaluation")
    ap.add_argument("--outputs", required=True, help="Raw outputs JSONL file")
    ap.add_argument("--objects", required=True, help="Detections JSON file")
    ap.add_argument("--out", required=True, help="Output path for formatted JSON")
    args = ap.parse_args()

    outputs = load_jsonl(args.outputs)
    detections = load_detections(args.objects)
    merged = merge(outputs, detections)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(merged, f, indent=2)

    print(f"Wrote {len(merged)} formatted records to {args.out}")


if __name__ == "__main__":
    main()
