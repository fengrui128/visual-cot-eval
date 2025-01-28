"""
Parse chain-of-thought reasoning steps from model output text.
"""

import re
from typing import List


_NUMBERED_STEP_RE = re.compile(
    r'(?:step\s*\d+[\s:.)-]+|^\d+[\s:.)-]+)',
    re.IGNORECASE | re.MULTILINE
)


class CoTParser:
    """Parse reasoning steps from raw model output text."""

    def __init__(self, min_step_length: int = 8):
        self.min_step_length = min_step_length

    def parse(self, text: str) -> List[str]:
        """Parse text into a list of reasoning step strings."""
        text = text.strip()
        if not text:
            return []

        steps = self._parse_numbered(text)
        if len(steps) >= 2:
            return steps

        # TODO: handle free-form paragraphs
        return [text]

    def _parse_numbered(self, text: str) -> List[str]:
        """Split on numbered step markers."""
        parts = _NUMBERED_STEP_RE.split(text)
        steps = []
        for part in parts:
            part = part.strip()
            if len(part) >= self.min_step_length:
                steps.append(part)
        return steps
