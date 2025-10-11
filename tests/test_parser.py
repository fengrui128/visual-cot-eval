"""Tests for CoTParser."""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from vcot_eval.parser import CoTParser


@pytest.fixture
def parser():
    return CoTParser()


class TestNumberedSteps:
    def test_basic_numbered(self, parser):
        text = "Step 1: The cat is on the mat. Step 2: The mat is blue. Step 3: Therefore, blue."
        steps = parser.parse(text)
        assert len(steps) == 3
        assert "cat" in steps[0]
        assert "mat" in steps[1]

    def test_numbered_with_period(self, parser):
        text = "1. First observation. 2. Second observation. 3. Conclusion."
        steps = parser.parse(text)
        assert len(steps) == 3

    def test_numbered_with_paren(self, parser):
        text = "1) There is a dog. 2) The dog is brown. 3) Answer: brown."
        steps = parser.parse(text)
        assert len(steps) == 3

    def test_step_colon_format(self, parser):
        text = "Step 1: I see a red car.\nStep 2: The car is parked.\nStep 3: It is red."
        steps = parser.parse(text)
        assert len(steps) == 3

    def test_case_insensitive_step(self, parser):
        text = "STEP 1: Observation one. STEP 2: Observation two."
        steps = parser.parse(text)
        assert len(steps) == 2


class TestFreeformParsing:
    def test_paragraph_split(self, parser):
        text = "There is a dog in the scene.\n\nThe dog appears to be brown.\n\nTherefore the answer is brown."
        steps = parser.parse(text)
        assert len(steps) == 3

    def test_sentence_split_fallback(self, parser):
        text = "I can see a large tree. The tree has green leaves. There are birds in the branches."
        steps = parser.parse(text)
        assert len(steps) == 3

    def test_single_sentence_returns_one(self, parser):
        text = "The answer is yes."
        steps = parser.parse(text)
        assert len(steps) == 1

    def test_empty_string(self, parser):
        steps = parser.parse("")
        assert steps == []

    def test_whitespace_only(self, parser):
        steps = parser.parse("   \n\n  ")
        assert steps == []


class TestEdgeCases:
    def test_very_short_steps_filtered(self, parser):
        # "OK." is too short to be a useful step
        text = "Step 1: OK. Step 2: The car is red and parked on the street."
        steps = parser.parse(text)
        # The short step should be dropped
        assert all(len(s) >= parser.min_step_length for s in steps)

    def test_mixed_newlines(self, parser):
        text = "Step 1: First step here.\r\nStep 2: Second step here.\r\nStep 3: Third step."
        steps = parser.parse(text)
        assert len(steps) >= 2

    def test_no_markers_long_text(self, parser):
        text = (
            "Looking at the image I notice a bicycle leaning against a wall. "
            "The bicycle has red handlebars and appears to be in good condition. "
            "There is nobody riding it."
        )
        steps = parser.parse(text)
        assert len(steps) >= 1

    def test_returns_list(self, parser):
        steps = parser.parse("Step 1: Something. Step 2: Something else.")
        assert isinstance(steps, list)
        assert all(isinstance(s, str) for s in steps)
