"""
Faithfulness scoring for visual chain-of-thought reasoning.

Combines per-step grounding scores into:
  - step_scores: list of float in [0, 1], one per step
  - chain_score: aggregate faithfulness for the full chain
  - grounding_rate: fraction of steps that clear the grounding threshold
"""

from typing import Dict, List, Optional

from .grounding import GroundingChecker


class FaithfulnessEvaluator:
    """
    Evaluate faithfulness of a full CoT chain.

    Args:
        checker: GroundingChecker instance to use for per-step scoring
        grounding_threshold: minimum score for a step to count as grounded
        chain_agg: aggregation strategy for chain score ('mean' or 'min')
    """

    def __init__(
        self,
        checker: Optional[GroundingChecker] = None,
        grounding_threshold: float = 0.15,
        chain_agg: str = "mean",
    ):
        self.checker = checker or GroundingChecker()
        self.grounding_threshold = grounding_threshold
        if chain_agg not in ("mean", "min"):
            raise ValueError("chain_agg must be 'mean' or 'min'")
        self.chain_agg = chain_agg

    def evaluate(
        self,
        steps: List[str],
        detected_objects: List[str],
        image_regions: Optional[List[Dict]] = None,
    ) -> Dict:
        """
        Score all steps and return aggregate metrics.

        Returns:
            dict with keys: step_scores, chain_score, grounding_rate
        """
        if not steps:
            return {
                "step_scores": [],
                "chain_score": 0.0,
                "grounding_rate": 0.0,
            }

        step_scores = [
            self.checker.score_step(step, detected_objects, image_regions)
            for step in steps
        ]

        # Chain-level aggregation
        if self.chain_agg == "mean":
            chain_score = sum(step_scores) / len(step_scores)
        else:  # min
            chain_score = min(step_scores)

        grounded = sum(1 for s in step_scores if s >= self.grounding_threshold)
        grounding_rate = grounded / len(step_scores)

        return {
            "step_scores": step_scores,
            "chain_score": round(chain_score, 4),
            "grounding_rate": round(grounding_rate, 4),
        }

    def evaluate_batch(self, records: List[Dict]) -> List[Dict]:
        """Run evaluation over a list of annotation records."""
        results = []
        for rec in records:
            steps = rec.get("steps", [])
            detected_objects = rec.get("detected_objects", [])
            image_regions = rec.get("image_regions", None)
            result = self.evaluate(steps, detected_objects, image_regions)
            if "image_id" in rec:
                result["image_id"] = rec["image_id"]
            results.append(result)
        return results
