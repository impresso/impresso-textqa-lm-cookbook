"""Write an HTML ASR quality report (timeline + token heatmap) for content items.

Each content item is read from canonical audio records on S3, scored with the same
text, prefix and settings as lib/cli_textqalm.py, and rendered as one card that links
to the item in the Impresso web app.

Example:
    python lib/cli_textqalm_report.py \
        --canonical-base s3://112-canonical-final/RTS \
        --ids ana_media-1996-12-16-a-i0001 --output report.html
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict

from impresso_cookbook import get_transport_params, setup_logging, yield_s3_objects  # type: ignore
from smart_open import open as smart_open  # type: ignore

from impresso_textqa_lm.assessment import Assessor, ScoringConfig
from impresso_textqa_lm.canonical import (
    add_scoring_arguments,
    expand_inputs,
    iter_content_items,
    load_issue_metadata,
)
from impresso_textqa_lm.visualize import render_html_report, report_item

log = logging.getLogger(__name__)


def parse_arguments(args: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ids", nargs="+", required=True, help="Content item ids")
    p.add_argument(
        "--canonical-base",
        default="s3://112-canonical-final/RTS",
        help="Canonical prefix that holds SOURCE/issues and SOURCE/audios (default: %(default)s)",
    )
    p.add_argument("--output", required=True, help="HTML file to write")
    add_scoring_arguments(p)
    p.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    return p.parse_args(args)


def split_id(ci_id: str) -> tuple[str, int]:
    """Return (source, year) of an id like SOURCE-YYYY-MM-DD-a-i0001."""
    parts = ci_id.split("-")
    if len(parts) < 6 or not parts[-5].isdigit():
        raise ValueError(f"unexpected content item id: {ci_id}")
    return "-".join(parts[:-5]), int(parts[-5])


def _open(path: str):
    return smart_open(
        path, "r", encoding="utf-8", transport_params=get_transport_params(path)
    )


def load_items(base: str, ids: list[str]) -> dict[str, dict]:
    """Read merged transcripts and issue metadata, one pass per source-year."""
    wanted: dict[tuple, set] = defaultdict(set)
    for ci_id in ids:
        wanted[split_id(ci_id)].add(ci_id)
    records: dict[str, dict] = {}
    for (source, year), year_ids in wanted.items():
        root = f"{base.rstrip('/')}/{source}"
        with _open(f"{root}/issues/{source}-{year}-issues.jsonl.bz2") as fh:
            meta = load_issue_metadata(fh)
        files = expand_inputs([f"{root}/audios/{source}-{year}"], yield_s3_objects)
        for item in iter_content_items(files, "audios", _open, meta):
            if item["id"] in year_ids:
                records[item["id"]] = item
    missing = [i for i in ids if i not in records]
    if missing:
        log.warning("No text found for: %s", ", ".join(missing))
    return records


def main(args: list[str] | None = None) -> None:
    o = parse_arguments(args)
    setup_logging(o.log_level, None, logger=log)
    records = load_items(o.canonical_base, o.ids)
    if not records:
        log.error("Nothing to report")
        sys.exit(1)

    assessor = Assessor(ScoringConfig.from_args(o))
    items = []
    for ci_id in o.ids:
        if ci_id not in records:
            continue
        item = records[ci_id]
        source, year = split_id(ci_id)
        result = assessor.assess(
            item["ft"],
            language=item.get("lg"),
            source=source,
            year=year,
            diagnostics=True,
        )
        record = report_item(ci_id, result, o.medium)
        if record["qa_score"] is None:
            log.info("%s skipped (%s)", ci_id, record["skip_reason"])
        else:
            log.info(
                "%s qa=%.3f (%s) bpb=%.4f",
                ci_id,
                record["qa_score"],
                record["qa_band"],
                record["bpb"],
            )
        items.append(record)
    render_html_report(items, o.output)
    log.info("Wrote %s (%d items)", o.output, len(items))


if __name__ == "__main__":
    main()
