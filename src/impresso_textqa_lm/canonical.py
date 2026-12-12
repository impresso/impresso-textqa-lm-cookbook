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

import argparse
import json
import logging
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from .prefix import MEDIA

log = logging.getLogger(__name__)

Opener = Callable[[str], Any]


def add_scoring_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--revision", help="Model and tokenizer Hub revision")
    p.add_argument("--model", default="croissantllm/CroissantLLMBase")
    p.add_argument("--medium", default="radio", choices=MEDIA)
    p.add_argument(
        "--lm-lg",
        default="fr",
        help="Language the LM/calibration is meant for; items whose issue lg differs are skipped.",
    )
    p.add_argument("--min-words", type=int, default=20)
    p.add_argument("--window-size", type=int, default=512)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", choices=["cuda", "mps", "cpu"], default=None)
    p.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default=None)


def expand_inputs(
    infiles: Iterable[str], list_objects: Callable[[str, str], Iterable[str]]
) -> list[str]:
    """Expand S3 prefixes (not ending in .jsonl.bz2) into their .jsonl.bz2 objects."""
    files: list[str] = []
    for inp in infiles:
        if inp.startswith("s3://") and not inp.endswith(".jsonl.bz2"):
            bucket, _, prefix = inp[5:].partition("/")
            found = sorted(
                f"s3://{bucket}/{key}"
                for key in list_objects(bucket, prefix.rstrip("/") + "/")
                if key.endswith(".jsonl.bz2")
            )
            if not found:
                raise FileNotFoundError(f"No .jsonl.bz2 files under {inp}")
            files.extend(found)
        else:
            files.append(inp)
    return files


def extract_text_from_audio_record(audio_data: dict) -> dict[str, str]:
    """Map content-item id -> text for one canonical audio record (s/u/ss/t/tx)."""
    content_items: dict[str, str] = {}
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


def load_issue_metadata(lines: Iterable[str]) -> dict[str, dict]:
    """Map content-item id -> {lg, tp} from canonical issue JSONL lines."""
    meta: dict[str, dict] = {}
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
    issue_meta: dict[str, dict] | None = None,
) -> Iterator[dict]:
    """Yield {id, ft, lg, tp} per content item, merged over all record files.

    Content items can span several audio records, so all records of
    a newspaper-year are read before yielding.
    """
    if kind != "audios":
        raise NotImplementedError(f"canonical input kind {kind!r} is not supported yet")
    extract = extract_text_from_audio_record
    texts: dict[str, str] = {}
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
