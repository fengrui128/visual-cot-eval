"""
Generate evaluation reports from batch results.

Produces a summary dict and optionally writes JSON output.
"""

import json
import statistics
from pathlib import Path
from typing import Dict, List, Optional


def summarize(results: List[Dict]) -> Dict:
    """
    Aggregate per-record results into dataset-level summary statistics.

    Args:
        results: list of dicts as returned by FaithfulnessEvaluator.evaluate_batch

    Returns:
        summary dict with mean/std for chain_score, grounding_rate,
        and consistency_score (if present)
    """
    if not results:
        return {}

    chain_scores = [r["chain_score"] for r in results if "chain_score" in r]
    grounding_rates = [r["grounding_rate"] for r in results if "grounding_rate" in r]
    consistency_scores = [r["consistency_score"] for r in results if "consistency_score" in r]

    def _stats(values):
        if not values:
            return {}
        return {
            "mean": round(statistics.mean(values), 4),
            "std": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
            "min": round(min(values), 4),
            "max": round(max(values), 4),
        }

    summary = {
        "n_samples": len(results),
        "chain_faithfulness": _stats(chain_scores),
        "grounding_rate": _stats(grounding_rates),
    }

    if consistency_scores:
        summary["consistency"] = _stats(consistency_scores)

    return summary


def write_report(
    results: List[Dict],
    output_path: str,
    include_summary: bool = True,
) -> None:
    """
    Write full evaluation results (and optional summary) to a JSON file.

    Args:
        results: list of per-record result dicts
        output_path: path to write JSON output
        include_summary: if True, prepend a summary block to the output
    """
    out = {}
    if include_summary:
        out["summary"] = summarize(results)
    out["records"] = results

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Report written to {output_path}")


def print_summary(results: List[Dict]) -> None:
    """Print a human-readable summary to stdout."""
    summary = summarize(results)
    if not summary:
        print("No results to summarize.")
        return

    print(f"\n=== visual-cot-eval summary ({summary['n_samples']} samples) ===")
    cf = summary.get("chain_faithfulness", {})
    gr = summary.get("grounding_rate", {})
    co = summary.get("consistency", {})

    print(f"  Chain faithfulness : {cf.get('mean', 'n/a'):.4f}  (std {cf.get('std', 0):.4f})")
    print(f"  Grounding rate     : {gr.get('mean', 'n/a'):.4f}  (std {gr.get('std', 0):.4f})")
    if co:
        print(f"  Consistency score  : {co.get('mean', 'n/a'):.4f}  (std {co.get('std', 0):.4f})")
    else:
        print(f"  Consistency score  : not computed (run with consistency checker)")
    print()
