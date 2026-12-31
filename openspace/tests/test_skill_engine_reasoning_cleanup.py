"""Regression tests for reasoning blocks leaking into edited skills."""

from __future__ import annotations

from pathlib import Path

from openspace.skill_engine.evolver import _extract_evolution_finalization
from openspace.skill_engine.patch import fix_skill
from openspace.skill_engine.skill_utils import strip_reasoning_blocks

VALID_SKILL = "---\nname: demo\ndescription: Demo skill\n---\n\n# Demo\n\nOriginal body.\n"


def _make_skill(tmp_path: Path) -> Path:
    skill_dir = tmp_path / "demo"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(VALID_SKILL, encoding="utf-8")
    return skill_dir


def test_strip_reasoning_blocks_removes_paired_blocks() -> None:
    raw = (
        "<think>internal reasoning about the fix</think>\n"
        "---\nname: demo\ndescription: Demo skill\n---\n# Demo\n"
    )
    assert strip_reasoning_blocks(raw) == "---\nname: demo\ndescription: Demo skill\n---\n# Demo"


def test_strip_reasoning_blocks_is_case_insensitive_and_handles_think_variants() -> None:
    raw = "<THINKING>debug</THINKING>\n<reasoning>debug</reasoning>\n# Content"
    assert strip_reasoning_blocks(raw) == "# Content"


def test_strip_reasoning_blocks_drops_unclosed_opening_tag() -> None:
    assert strip_reasoning_blocks("<think>still reasoning and cut off") == ""


def test_fix_skill_strips_think_block_before_writing(tmp_path: Path) -> None:
    skill_dir = _make_skill(tmp_path)
    raw = (
        "<think>garbled reasoning in Arabic</think>\n\n"
        "---\nname: demo\ndescription: Demo skill\n---\n\n# Demo\n\nFixed body.\n"
    )

    result = fix_skill(skill_dir, raw)

    assert result.ok, result.error
    content = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    assert "garbled reasoning" not in content
    assert "Fixed body." in content


def test_fix_skill_rejects_garbage_and_restores_original(tmp_path: Path) -> None:
    skill_dir = _make_skill(tmp_path)
    garbage = (
        "*** Begin Files\n"
        "*** File: SKILL.md\n"
        "garbled output without frontmatter\n"
        "*** File: extra.txt\n"
        "should be rolled back\n"
        "*** End Files\n"
    )

    result = fix_skill(skill_dir, garbage)

    assert not result.ok
    assert "rolled back" in (result.error or "")
    assert (skill_dir / "SKILL.md").read_text(encoding="utf-8") == VALID_SKILL
    assert not (skill_dir / "extra.txt").exists()


def test_fix_skill_rejects_think_only_output(tmp_path: Path) -> None:
    skill_dir = _make_skill(tmp_path)

    result = fix_skill(skill_dir, "<think>only reasoning, no skill content</think>")

    assert not result.ok
    assert (skill_dir / "SKILL.md").read_text(encoding="utf-8") == VALID_SKILL


def test_extract_evolution_finalization_strips_think_block() -> None:
    raw = (
        "<think>reasoning before the edit</think>\n"
        "---\nname: demo\ndescription: Demo skill\n---\n# Demo\n"
        "*** Begin Evolution Finalization\n"
        '{"status": "complete", "change_summary": "x", '
        '"intent_spec": {"goal": "g"}, "eval_plan": {"checks": []}}\n'
        "*** End Evolution Finalization\n"
    )

    output, reason, found = _extract_evolution_finalization(raw)

    assert reason is None
    assert found is True
    assert output is not None
    assert "reasoning before the edit" not in output.edit_content
    assert output.edit_content.startswith("---\nname: demo")
