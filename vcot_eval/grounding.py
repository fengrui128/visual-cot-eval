"""
Check whether a reasoning step is grounded in the visual evidence.

TODO: implement proper token matching
"""

from typing import Dict, List, Optional


class GroundingChecker:
    """Score how grounded a reasoning step is in the visual evidence."""

    def score_step(
        self,
        step: str,
        detected_objects: List[str],
        image_regions: Optional[List[Dict]] = None,
    ) -> float:
        """
        Compute grounding score for a single reasoning step.

        Args:
            step: reasoning step text
            detected_objects: list of object label strings from detector
            image_regions: list of dicts with at least a 'label' key

        Returns:
            float in [0, 1]
        """
        # TODO: implement token overlap scoring
        if not step or not detected_objects:
            return 0.0

        step_lower = step.lower()
        matched = sum(1 for obj in detected_objects if obj.lower() in step_lower)
        return min(1.0, matched / max(1, len(detected_objects)))

    def is_grounded(self, step: str, detected_objects: List[str],
                    image_regions: Optional[List[Dict]] = None,
                    threshold: float = 0.15) -> bool:
        return self.score_step(step, detected_objects, image_regions) >= threshold
