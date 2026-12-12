import bz2
import json
import sys
from pathlib import Path

import pytest

from impresso_textqa_lm.canonical import (
    extract_text_from_audio_record,
    iter_content_items,
    load_issue_metadata,
)
from impresso_textqa_lm.prefix import build_prefix

CI1 = "ana_media-1975-11-08-a-i0001"
CI2 = "ana_media-1975-11-08-a-i0002"


def _tokens(*words):
    return [{"tx": w} for w in words]


AUDIO_RECORD = {
    "id": "ana_media-1975-11-08-a-r0001",
    "s": [
        {"pOf": CI1, "u": [{"ss": [{"t": _tokens("Bonsoir", "à", "tous")}]}]},
        {"pOf": CI2, "u": [{"ss": [{"t": _tokens("Le", "Conseil", "fédéral")}]}]},
        {"pOf": CI1, "u": [{"ss": [{"t": _tokens("et", "bonne", "soirée", "")}]}]},
        {"u": [{"ss": [{"t": _tokens("orphan")}]}]},
    ],
}

ISSUE = {
    "id": "ana_media-1975-11-08-a",
    "i": [
        {"m": {"id": CI1, "lg": "fr", "tp": "radio_broadcast_episode"}},
        {"m": {"id": CI2, "lg": "de", "tp": "radio_broadcast_episode"}},
    ],
}


def test_extract_audio_record_groups_by_pOf_and_skips_empty():
    # Same behaviour as langident's _extract_text_from_audio_record.
    assert extract_text_from_audio_record(AUDIO_RECORD) == {
        CI1: "Bonsoir à tous et bonne soirée",
        CI2: "Le Conseil fédéral",
    }


def test_iter_content_items_merges_records_and_metadata(tmp_path):
    p1 = tmp_path / "a-1.jsonl.bz2"
    p2 = tmp_path / "a-2.jsonl.bz2"
    second = {"s": [{"pOf": CI1, "u": [{"ss": [{"t": _tokens("Fin")}]}]}]}
    for path, rec in ((p1, AUDIO_RECORD), (p2, second)):
        with bz2.open(path, "wt", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n\n")
    meta = load_issue_metadata([json.dumps(ISSUE)])
    items = {
        it["id"]: it
        for it in iter_content_items(
            [str(p1), str(p2)], "audios", lambda p: bz2.open(p, "rt"), meta
        )
    }
    assert items[CI1]["ft"] == "Bonsoir à tous et bonne soirée Fin"
    assert items[CI1]["lg"] == "fr"
    assert items[CI2]["lg"] == "de"


def test_pages_not_supported():
    with pytest.raises(NotImplementedError):
        list(iter_content_items([], "pages", open))


def test_build_prefix():
    assert build_prefix("radio", "fr", "ana_media", 1975) == (
        "Transcription d'une émission de radio francophone (ana_media, 1975) :\n"
    )
    assert build_prefix("radio", "fr") == "Transcription d'une émission de radio francophone :\n"
    assert build_prefix("none", "fr", "x", 1900) == ""
    assert build_prefix("radio", "rm") == ""
    with pytest.raises(ValueError):
        build_prefix("tv", "fr")


def test_cli_textqalm_heuristics_only(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
    import cli_textqalm

    long_text = " ".join(f"mot{i}" for i in range(30)).split()
    rec = {"s": [
        {"pOf": CI1, "u": [{"ss": [{"t": _tokens(*long_text)}]}]},
        {"pOf": CI2, "u": [{"ss": [{"t": _tokens(*long_text)}]}]},
        {"pOf": "ana_media-1975-11-08-a-i0003", "u": [{"ss": [{"t": _tokens("court")}]}]},
    ]}
    infile = tmp_path / "ana_media-1975-11-08-audios.jsonl.bz2"
    with bz2.open(infile, "wt", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    issue = tmp_path / "issues.jsonl"
    issue.write_text(json.dumps(ISSUE) + "\n", encoding="utf-8")
    out = tmp_path / "out.jsonl"

    cli_textqalm.main([
        "--infile", str(infile), "--issue-file", str(issue), "--outfile", str(out),
        "--heuristics-only", "--lm-lg", "fr", "--run-id", "test-run",
    ])
    rows = {r["id"]: r for r in map(json.loads, out.read_text().splitlines())}
    assert rows[CI1]["num_words"] == 30 and rows[CI1]["skip_reason"] == "heuristics_only"
    assert rows[CI1]["textqa_run_id"] == "test-run" and rows[CI1]["qa_score"] is None
    assert rows[CI2]["skip_reason"] == "issue_lg=de"
    assert rows["ana_media-1975-11-08-a-i0003"]["skip_reason"] == "too_short"


def test_report_links_impresso_app(tmp_path):
    from impresso_textqa_lm.visualize import render_html_report

    out = render_html_report(
        [{"ci_id": CI1, "qa_score": 0.9, "qa_band": "high", "bpb": 0.7}], tmp_path / "r.html"
    )
    assert f"https://dev.impresso-project.ch/app/audio-content-item/{CI1}" in out.read_text()
