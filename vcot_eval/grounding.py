"""
Check whether a reasoning step is grounded in the visual evidence.

Grounding is measured by token overlap between the step text and:
  - detected object labels
  - image region labels

NLP-based matching (lemmatization + fuzzy prefix), not a vision model.
"""

import string
from typing import Dict, List, Optional

# TODO: consider adding spacy for lemmatization; currently doing basic stemming
# TODO: weight region hits higher if bbox area is large (more salient)


_STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "i", "it", "its", "this", "that", "these", "those", "can", "see",
    "there", "appears", "seem", "seems", "look", "looks", "therefore",
    "so", "and", "or", "but", "of", "in", "on", "at", "to", "for",
    "with", "by", "from", "has", "have", "do", "does", "not", "no",
}


def _tokenize(text: str) -> List[str]:
    """Lowercase, strip punctuation, remove stop words."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    return [t for t in tokens if t not in _STOP_WORDS and len(t) > 2]


def _simple_stem(word: str) -> str:
    """Rough suffix stripping."""
    for suffix in ("ing", "tion", "ed", "er", "es", "ly", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


class GroundingChecker:
    """Score how grounded a reasoning step is in the visual evidence."""

    def __init__(self, stem: bool = True):
        self.stem = stem

    def score_step(
        self,
        step: str,
        detected_objects: List[str],
        image_regions: Optional[List[Dict]] = None,
    ) -> float:
        """
        Compute grounding score for a single reasoning step.

        Returns float in [0, 1].
        """
        if not step:
            return 0.0

        step_tokens = _tokenize(step)
        if not step_tokens:
            return 0.0

        evidence_tokens = set()
        for obj in detected_objects:
            for t in _tokenize(obj):
                evidence_tokens.add(t)
                if self.stem:
                    evidence_tokens.add(_simple_stem(t))

        if image_regions:
            for region in image_regions:
                label = region.get("label", "")
                for t in _tokenize(label):
                    evidence_tokens.add(t)
                    if self.stem:
                        evidence_tokens.add(_simple_stem(t))

        if not evidence_tokens:
            return 0.0

        matched = 0
        for token in step_tokens:
            t = _simple_stem(token) if self.stem else token
            if token in evidence_tokens or t in evidence_tokens:
                matched += 1

        raw = matched / len(step_tokens)

        # Bonus for verbatim object label match
        step_lower = step.lower()
        bonus = 0.0
        for obj in detected_objects:
            if obj.lower() in step_lower:
                bonus = 0.15
                break

        return min(1.0, raw + bonus)

    def is_grounded(self, step: str, detected_objects: List[str],
                    image_regions: Optional[List[Dict]] = None,
                    threshold: float = 0.15) -> bool:
        return self.score_step(step, detected_objects, image_regions) >= threshold
