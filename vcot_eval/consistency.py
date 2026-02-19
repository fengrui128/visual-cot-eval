"""
Logical consistency checking across reasoning steps.

Detects cases where two steps make contradictory claims about the same
object or attribute — e.g., "the car is red" followed by "the car is blue".

This is heuristic-based. It's not sound or complete but catches common
self-contradiction patterns in VLM outputs.
"""

import re
from itertools import combinations
from typing import Dict, List, Tuple

# TODO: extend with coreference resolution so "it" can match earlier mentions
# TODO: add negation handling ("there is no dog" vs "the dog is brown")


_COLORS = {
    "red", "blue", "green", "yellow", "orange", "purple", "pink",
    "black", "white", "gray", "grey", "brown", "beige", "cyan", "magenta",
}

_QUANTITIES = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "single", "multiple", "several", "many", "few", "no", "none",
}

_POSITIONS = {
    "left", "right", "top", "bottom", "center", "middle", "above", "below",
    "front", "back", "foreground", "background",
}

_ATTRIBUTE_GROUPS = [_COLORS, _QUANTITIES, _POSITIONS]


def _extract_attributes(text: str) -> Dict[str, str]:
    """Extract (rough) object-attribute pairs from text."""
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
    """
    Check for logical consistency across a list of reasoning steps.

    Returns a list of detected contradictions, each as a dict with:
      - step_i, step_j: indices of the conflicting steps (0-based)
      - object: the noun the contradiction is about
      - claim_i, claim_j: the conflicting attribute values
    """

    def check(self, steps: List[str]) -> List[Dict]:
        """Detect contradictions across all pairs of steps."""
        if len(steps) < 2:
            return []

        step_attrs = [_extract_attributes(step) for step in steps]
        contradictions = []

        for i, j in combinations(range(len(steps)), 2):
            attrs_i = step_attrs[i]
            attrs_j = step_attrs[j]

            for noun in set(attrs_i) & set(attrs_j):
                val_i = attrs_i[noun]
                val_j = attrs_j[noun]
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
        """
        Return a scalar consistency score in [0, 1].

        1.0 = no contradictions detected
        0.0 = every possible pair contradicts
        """
        if len(steps) < 2:
            return 1.0

        contradictions = self.check(steps)
        n_pairs = len(steps) * (len(steps) - 1) // 2
        penalty = len(contradictions) / n_pairs
        return round(max(0.0, 1.0 - penalty), 4)
