"""
Parse chain-of-thought reasoning steps from model output text.

Handles both numbered steps ("Step 1: ...") and free-form paragraphs.
"""

import re
from typing import List


_NUMBERED_STEP_RE = re.compile(
    r'(?:step\s*\d+[\s:.)-]+|^\d+[\s:.)-]+)',
    re.IGNORECASE | re.MULTILINE
)

_SENT_BOUNDARY_RE = re.compile(r'(?<=[.!?])\s+')


class CoTParser:
    """Parse reasoning steps from raw model output text."""

    def __init__(self, min_step_length: int = 8):
        self.min_step_length = min_step_length

    def parse(self, text: str) -> List[str]:
        """
        Parse text into a list of reasoning step strings.

        Tries numbered-step format first; falls back to paragraph/sentence split.
        """
        text = text.strip()
        if not text:
            return []

        steps = self._parse_numbered(text)
        if len(steps) >= 2:
            return steps

        steps = self._parse_paragraphs(text)
        if len(steps) >= 2:
            return steps

        return self._parse_sentences(text)

    def _parse_numbered(self, text: str) -> List[str]:
        """Split on numbered step markers."""
        parts = _NUMBERED_STEP_RE.split(text)
        steps = []
        for part in parts:
            part = part.strip()
            if len(part) >= self.min_step_length:
                steps.append(part)
        return steps

    def _parse_paragraphs(self, text: str) -> List[str]:
        """Split on blank lines."""
        paragraphs = re.split(r'\n\s*\n', text)
        steps = []
        for p in paragraphs:
            p = p.strip()
            if len(p) >= self.min_step_length:
                steps.append(p)
        return steps

    def _parse_sentences(self, text: str) -> List[str]:
        """Last resort: split on sentence boundaries."""
        sentences = _SENT_BOUNDARY_RE.split(text)
        steps = []
        for s in sentences:
            s = s.strip()
            if len(s) >= self.min_step_length:
                steps.append(s)
        return steps
