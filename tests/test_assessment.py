"""Eligibility and standalone output policies, without model weights."""

import json
from unittest.mock import Mock

import pytest

from impresso_textqa_lm import cli
from impresso_textqa_lm.assessment import Assessor, ScoringConfig
from impresso_textqa_lm.prefix import build_prefix
from impresso_textqa_lm.scorer import summarize_losses


@pytest.mark.parametrize(
    "text,language,reason",
    [
        ("  ", "de", "empty_text"),
        ("court", "de", "issue_lg=de"),
        ("court", "fr", "too_short"),
        ("court", None, "too_short"),
        ("un deux", None, "heuristics_only"),
    ],
)
def test_canonical_eligibility_before_loading_model(
    monkeypatch, text, language, reason
):
    factory = Mock()
    monkeypatch.setattr("impresso_textqa_lm.assessment.CausalLMScorer", factory)
    assessor = Assessor(ScoringConfig(lm_lg="fr", min_words=2, heuristics_only=True))
    result = assessor.assess(text, language=language, source="j_midi", year=1940)
    assert result.skip_reason == reason
    assert result.qa is None and result.lm is None
    assert (result.heuristics is not None) == (
        reason in {"too_short", "heuristics_only"}
    )
    factory.assert_not_called()


def test_standalone_language_spacing_and_skips(tmp_path, monkeypatch):
    path = tmp_path / "input.jsonl"
    output = tmp_path / "results.jsonl"
    text = "d 'Avignon , guten Abend"
    items = [
        {"id": "RTS-1980-01-01-a-i0001", "lg": "de", "ft": text},
        {"id": "short", "lg": "fr", "ft": "court"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in items))
    model = Mock()
    model.score.return_value = summarize_losses(
        "test", text, [0, 2, len(text)], [1.0, 2.0]
    )
    factory = Mock(return_value=model)
    monkeypatch.setattr("impresso_textqa_lm.assessment.CausalLMScorer", factory)
    args = ["-i", str(path), "-o", str(output), "--min-words", "2"]
    cli.main([*args, "--no-fix-french-spacing"])
    model.score.assert_called_once_with(
        text,
        prefix=build_prefix("radio", "de", "RTS", 1980),
        return_tokens=False,
        return_windows=False,
    )
    row = json.loads(output.read_text())
    assert row["lg"] == "de" and row["ci_id"] == items[0]["id"]
    assert "qa_score" in row and "skip_reason" not in row
    cli.main([*args, "--heuristics-only"])
    heur = json.loads(output.read_text())
    assert heur["num_chars"] == len("d'Avignon, guten Abend")
    assert "qa_score" not in heur and "skip_reason" not in heur
    factory.assert_called_once()


def test_standalone_load_failure_preserves_existing_output(tmp_path, monkeypatch):
    output = tmp_path / "existing.jsonl"
    output.write_text("previous")
    monkeypatch.setattr(
        "impresso_textqa_lm.assessment.CausalLMScorer",
        Mock(side_effect=RuntimeError("model unavailable")),
    )
    with pytest.raises(RuntimeError, match="model unavailable"):
        cli.main(["-i", "input.jsonl", "-o", str(output)])
    assert output.read_text() == "previous"
