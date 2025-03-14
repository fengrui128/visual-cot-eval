"""
Faithfulness scoring for visual chain-of-thought reasoning.

Step-level scoring: per-step grounding scores.
"""

from typing import Dict, List, Optional

from .grounding import GroundingChecker


class FaithfulnessEvaluator:
    """Evaluate faithfulness of a full CoT chain."""

    def __init__(
        self,
        checker: Optional[GroundingChecker] = None,
        grounding_threshold: float = 0.15,
    ):
        self.checker = checker or GroundingChecker()
        self.grounding_threshold = grounding_threshold

    def evaluate(
        self,
        steps: List[str],
        detected_objects: List[str],
        image_regions: Optional[List[Dict]] = None,
    ) -> Dict:
        """
        Score all steps and return step-level metrics.

        Returns:
            dict with step_scores and grounding_rate
        """
        if not steps:
            return {"step_scores": [], "grounding_rate": 0.0}

        step_scores = [
            self.checker.score_step(step, detected_objects, image_regions)
            for step in steps
        ]

        grounded = sum(1 for s in step_scores if s >= self.grounding_threshold)
        grounding_rate = grounded / len(step_scores)

        return {
            "step_scores": step_scores,
            "grounding_rate": round(grounding_rate, 4),
        }
