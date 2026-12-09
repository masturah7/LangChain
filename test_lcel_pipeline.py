"""Unit tests for lcel_pipeline.py

Uses FakeListChatModel so no API key or network access is required.
"""
import os
import sys

# Make the project folder importable so we can import lcel_pipeline.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from lcel_pipeline import (
    decompose_prompt,
    parse_numbered_subquestions,
    parse_subq_runnable,
)


def _make_decomposer(responses):
    """Build a decomposer chain (prompt | fake model) with canned replies."""
    fake_llm = FakeListChatModel(responses=responses)
    return decompose_prompt | fake_llm


def test_decomposer_returns_at_most_three_subquestions():
    """Even if the model returns more than 3 numbered lines, keep at most 3."""
    decomposer = _make_decomposer([
        "1. What is latency?\n2. How is it measured?\n3. How to reduce it?\n4. Bonus question"
    ])
    result = decomposer.invoke(
        {"question": "How can I reduce latency in a web app that serves ML predictions?"}
    )
    subqs = parse_subq_runnable.invoke(result)

    assert len(subqs) <= 3
    assert subqs == ["What is latency?", "How is it measured?", "How to reduce it?"]


def test_decomposer_fallback_treats_whole_text_as_one_subquestion():
    """If the model returns no numbered list, the whole reply is one sub-question."""
    decomposer = _make_decomposer(["Just a plain sentence with no numbers at all."])
    result = decomposer.invoke({"question": "Anything"})
    subqs = parse_subq_runnable.invoke(result)

    assert len(subqs) == 1
    assert subqs[0] == "Just a plain sentence with no numbers at all."


class _FakeMsg:
    """Small stand-in for a BaseMessage with a .content attribute."""

    def __init__(self, content):
        self.content = content


def test_parse_numbered_subquestions_accepts_dot_and_paren():
    """Both '1.' and '1)' numbered formats are recognised; blanks are skipped."""
    subqs = parse_numbered_subquestions(_FakeMsg("1) First item\n2. Second item\n   garbage line"))
    assert subqs == ["First item", "Second item"]