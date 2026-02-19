#!/usr/bin/env python3
"""
Evaluate faithfulness of VLM chain-of-thought outputs.

Usage:
    python scripts/evaluate.py --input data/my_outputs.json --output results/eval_out.json
    python scripts/evaluate.py --input data/my_outputs.json --no-report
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
from vcot_eval.report import print_summary, write_report


def load_records(path: str):
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of records in {path}")
    return data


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

        result = {
            "image_id": image_id,
            "n_steps": len(steps),
            "step_scores": faith_result["step_scores"],
            "chain_score": faith_result["chain_score"],
            "grounding_rate": faith_result["grounding_rate"],
            "consistency_score": consistency_score,
        }
        results.append(result)

    return results


def main():
    parser_cli = argparse.ArgumentParser(description="Evaluate visual CoT faithfulness")
    parser_cli.add_argument("--input", required=True, help="Path to input JSON file")
    parser_cli.add_argument("--output", default=None, help="Path to write results JSON")
    parser_cli.add_argument("--grounding-threshold", type=float, default=0.15)
    parser_cli.add_argument("--chain-agg", choices=["mean", "min"], default="mean")
    parser_cli.add_argument("--no-report", action="store_true",
                            help="Skip printing summary to stdout")
    args = parser_cli.parse_args()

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

    if not args.no_report:
        print_summary(results)

    if args.output:
        write_report(results, args.output)


if __name__ == "__main__":
    main()
