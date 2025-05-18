#!/usr/bin/env python3
"""
Evaluate faithfulness of VLM chain-of-thought outputs.

Usage:
    python scripts/evaluate.py --input data/my_outputs.json --output results/eval_out.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from vcot_eval.parser import CoTParser
from vcot_eval.grounding import GroundingChecker
from vcot_eval.faithfulness import FaithfulnessEvaluator
from vcot_eval.consistency import ConsistencyChecker


def load_records(path: str):
    with open(path) as f:
        return json.load(f)


def run_evaluation(records, parser, evaluator, consistency_checker):
    results = []
    for rec in records:
        image_id = rec.get("image_id", "unknown")
        model_output = rec.get("model_output", "")
        detected_objects = rec.get("detected_objects", [])
        image_regions = rec.get("image_regions", None)

        steps = parser.parse(model_output)
        faith_result = evaluator.evaluate(steps, detected_objects, image_regions)
        consistency_score = consistency_checker.consistency_score(steps)

        results.append({
            "image_id": image_id,
            "n_steps": len(steps),
            "step_scores": faith_result["step_scores"],
            "chain_score": faith_result["chain_score"],
            "grounding_rate": faith_result["grounding_rate"],
            "consistency_score": consistency_score,
        })

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default=None)
    ap.add_argument("--grounding-threshold", type=float, default=0.15)
    ap.add_argument("--chain-agg", choices=["mean", "min"], default="mean")
    args = ap.parse_args()

    records = load_records(args.input)
    print(f"Loaded {len(records)} records from {args.input}")

    cot_parser = CoTParser()
    checker = GroundingChecker()
    evaluator = FaithfulnessEvaluator(
        checker=checker,
        grounding_threshold=args.grounding_threshold,
        chain_agg=args.chain_agg,
    )
    consistency_checker = ConsistencyChecker()

    results = run_evaluation(records, cot_parser, evaluator, consistency_checker)

    # Print quick summary
    chain_scores = [r["chain_score"] for r in results]
    grounding_rates = [r["grounding_rate"] for r in results]
    print(f"Mean chain score:   {sum(chain_scores)/len(chain_scores):.4f}")
    print(f"Mean grounding rate: {sum(grounding_rates)/len(grounding_rates):.4f}")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
