"""Read content-item texts from Impresso canonical audio records.

The text extraction mirrors `_extract_text_from_audio_record` in
impresso-language-identification-cookbook (lib/impresso_langident_systems.py) so
that textqa scores and langident results refer to the same text per content-item
`id`. Keep the two in sync (see tests/test_canonical.py) until the helper moves to
impresso_cookbook.

Canonical pages are not supported yet: langident's page extraction does
dehyphenation and glyph-spacing handling that must be shared, not re-implemented.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Dict, Iterable, Iterator, Optional

log = logging.getLogger(__name__)

Opener = Callable[[str], Any]


def extract_text_from_audio_record(audio_data: dict) -> Dict[str, str]:
    """Map content-item id -> text for one canonical audio record (s/u/ss/t/tx)."""
    content_items: Dict[str, str] = {}
    for section in audio_data.get("s", []):
        ci_id = section.get("pOf")
        if not ci_id:
            continue
        content_items.setdefault(ci_id, "")
        tokens = [
            tok["tx"]
            for utt in section.get("u", [])
            for seg in utt.get("ss", [])
            for tok in seg.get("t", [])
            if tok.get("tx") and tok["tx"].strip()
        ]
        if tokens:
            text = " ".join(tokens)
            content_items[ci_id] = (
                content_items[ci_id] + " " + text if content_items[ci_id] else text
            )
    return content_items


def load_issue_metadata(lines: Iterable[str]) -> Dict[str, dict]:
    """Map content-item id -> {lg, tp} from canonical issue JSONL lines."""
    meta: Dict[str, dict] = {}
    for line in lines:
        if not line.strip():
            continue
        issue = json.loads(line)
        for ci in issue.get("i", []):
            m = ci.get("m", {})
            if m.get("id"):
                meta[m["id"]] = {"lg": m.get("lg"), "tp": m.get("tp")}
    return meta


def iter_content_items(
    record_files: Iterable[str],
    kind: str,
    opener: Opener,
    issue_meta: Optional[Dict[str, dict]] = None,
) -> Iterator[dict]:
    """Yield {id, ft, lg, tp} per content item, merged over all record files.

    Content items can span several audio records, so all records of
    a newspaper-year are read before yielding.
    """
    if kind != "audios":
        raise NotImplementedError(f"canonical input kind {kind!r} is not supported yet")
    extract = extract_text_from_audio_record
    texts: Dict[str, str] = {}
    for path in record_files:
        log.info("Reading canonical %s: %s", kind, path)
        with opener(path) as fh:
            for line in fh:
                if not line.strip():
                    continue
                for ci_id, text in extract(json.loads(line)).items():
                    texts[ci_id] = texts[ci_id] + " " + text if ci_id in texts else text
    issue_meta = issue_meta or {}
    for ci_id, text in texts.items():
        m = issue_meta.get(ci_id, {})
        yield {
            "id": ci_id,
            "ft": " ".join(text.split()),
            "lg": m.get("lg"),
            "tp": m.get("tp"),
        }
