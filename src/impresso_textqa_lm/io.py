"""Input/output helpers for plain-text radio transcripts and Impresso JSONL files."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence

try:
    from smart_open import open as smart_open
except ImportError:  # pragma: no cover - fallback for local-only runs
    smart_open = open  # type: ignore[assignment]

# Matches e.g. RVichy-1942-10-11-a-i0001_unsegmented.txt or j_midi-1995-01-20-a-i0001_unsegmented.txt
_RE_IMPRESSO_FILENAME = re.compile(
    r"^(?P<collection>[A-Za-z0-9_]+)-(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"
)


@dataclass
class Document:
    ci_id: str
    text: str
    lg: str = "fr"
    collection: Optional[str] = None
    year: Optional[int] = None
    decade: Optional[int] = None
    source: Optional[str] = None


def parse_filename_metadata(filename: str) -> tuple[Optional[str], Optional[int], Optional[int]]:
    """Extract (collection, year, decade) from an Impresso-style filename."""
    stem = Path(filename).name
    m = _RE_IMPRESSO_FILENAME.match(stem)
    if not m:
        return None, None, None
    collection = m.group("collection")
    year = int(m.group("year"))
    decade = (year // 10) * 10
    return collection, year, decade


def iter_documents(
    inputs: Sequence[str],
    text_field: str = "ft",
    id_field: str = "id",
    default_lang: str = "fr",
    glob_pattern: str = "*.txt",
) -> Iterator[Document]:
    """Yield Document objects from directories of .txt files, individual .txt files, or JSONL(.bz2/.gz)."""
    for inp in inputs:
        p = Path(inp)
        if p.is_dir():
            for txt_path in sorted(p.glob(glob_pattern)):
                if not txt_path.is_file():
                    continue
                collection, year, decade = parse_filename_metadata(txt_path.name)
                ci_id = txt_path.stem.removesuffix("_unsegmented")
                text = txt_path.read_text(encoding="utf-8", errors="replace")
                yield Document(
                    ci_id=ci_id,
                    text=text,
                    lg=default_lang,
                    collection=collection,
                    year=year,
                    decade=decade,
                    source=str(txt_path),
                )
        elif inp.endswith(".txt") and p.is_file():
            collection, year, decade = parse_filename_metadata(p.name)
            ci_id = p.stem.removesuffix("_unsegmented")
            text = p.read_text(encoding="utf-8", errors="replace")
            yield Document(
                ci_id=ci_id,
                text=text,
                lg=default_lang,
                collection=collection,
                year=year,
                decade=decade,
                source=str(p),
            )
        else:
            # JSONL / JSONL.bz2 / JSONL.gz / s3://...
            with smart_open(inp, "r", encoding="utf-8") as fh:
                for line_no, line in enumerate(fh, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    ci_id = str(obj.get(id_field) or obj.get("ci_id") or f"{inp}:{line_no}")
                    text = obj.get(text_field, "")
                    lg = obj.get("lg", default_lang)
                    collection, year, decade = parse_filename_metadata(ci_id)
                    yield Document(
                        ci_id=ci_id,
                        text=text,
                        lg=lg,
                        collection=collection,
                        year=year,
                        decade=decade,
                        source=inp,
                    )
