"""
Logical consistency checking across reasoning steps.

Detects cases where two steps make contradictory claims about the same
object or attribute — e.g., "the car is red" followed by "the car is blue".

Heuristic-based, not complete. Catches common self-contradiction patterns.
"""

import re
from itertools import combinations
from typing import Dict, List

# TODO: add negation handling ("there is no dog" vs "the dog is brown")

_COLORS = {
    "red", "blue", "green", "yellow", "orange", "purple", "pink",
    "black", "white", "gray", "grey", "brown",
}

_QUANTITIES = {
    "one", "two", "three", "four", "five",
    "single", "multiple", "several", "many", "few", "no", "none",
}

_POSITIONS = {
    "left", "right", "top", "bottom", "center", "middle",
    "above", "below", "front", "back",
}

_ATTRIBUTE_GROUPS = [_COLORS, _QUANTITIES, _POSITIONS]


def _extract_attributes(text: str) -> Dict[str, str]:
    text = text.lower()
    pairs = {}

    for m in re.finditer(r'the\s+(\w+)\s+(?:is|are|was|were)\s+(\w+)', text):
        noun, attr = m.group(1), m.group(2)
        if any(attr in grp for grp in _ATTRIBUTE_GROUPS):
            pairs[noun] = attr

    for grp in _ATTRIBUTE_GROUPS:
        for attr in grp:
            for m in re.finditer(rf'\b{attr}\s+(\w+)', text):
                noun = m.group(1)
                if noun not in {"and", "or", "the", "a", "an"}:
                    pairs.setdefault(noun, attr)

    return pairs


class ConsistencyChecker:
    """Check for logical consistency across a list of reasoning steps."""

    def check(self, steps: List[str]) -> List[Dict]:
        """Detect contradictions across all pairs of steps."""
        if len(steps) < 2:
            return []

        step_attrs = [_extract_attributes(step) for step in steps]
        contradictions = []

        for i, j in combinations(range(len(steps)), 2):
            for noun in set(step_attrs[i]) & set(step_attrs[j]):
                val_i = step_attrs[i][noun]
                val_j = step_attrs[j][noun]
                if val_i != val_j:
                    for grp in _ATTRIBUTE_GROUPS:
                        if val_i in grp and val_j in grp:
                            contradictions.append({
                                "step_i": i,
                                "step_j": j,
                                "object": noun,
                                "claim_i": val_i,
                                "claim_j": val_j,
                            })
                            break

        return contradictions

    def consistency_score(self, steps: List[str]) -> float:
        """Return scalar consistency score in [0, 1]. 1.0 = no contradictions."""
        if len(steps) < 2:
            return 1.0
        contradictions = self.check(steps)
        n_pairs = len(steps) * (len(steps) - 1) // 2
        return round(max(0.0, 1.0 - len(contradictions) / n_pairs), 4)
