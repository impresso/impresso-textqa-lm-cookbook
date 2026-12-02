#!/usr/bin/env python3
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
from typing import Dict, List, Optional

from smart_open import open as smart_open  # type: ignore

from impresso_cookbook import get_transport_params, setup_logging  # type: ignore

from cli_textqalm import expand_inputs
from impresso_textqa_lm.calibration import calibrate_qa
from impresso_textqa_lm.canonical import iter_content_items, load_issue_metadata
from impresso_textqa_lm.heuristics import compute_heuristics, normalize_text
from impresso_textqa_lm.prefix import MEDIA, build_prefix
from impresso_textqa_lm.visualize import render_html_report

log = logging.getLogger(__name__)


def parse_arguments(args: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ids", nargs="+", required=True, help="Content item ids")
    p.add_argument(
        "--canonical-base",
        default="s3://112-canonical-final/RTS",
        help="Canonical prefix that holds SOURCE/issues and SOURCE/audios (default: %(default)s)",
    )
    p.add_argument("--output", required=True, help="HTML file to write")
    p.add_argument("--model", default="croissantllm/CroissantLLMBase")
    p.add_argument("--medium", default="radio", choices=MEDIA)
    p.add_argument("--lm-lg", default="fr")
    p.add_argument("--window-size", type=int, default=512)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--device", choices=["cuda", "mps", "cpu"], default=None)
    p.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default=None)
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
    return smart_open(path, "r", encoding="utf-8", transport_params=get_transport_params(path))


def load_texts(base: str, ids: List[str]) -> Dict[str, str]:
    """Read the full text of each id, one pass per source-year."""
    wanted: Dict[tuple, set] = defaultdict(set)
    for ci_id in ids:
        wanted[split_id(ci_id)].add(ci_id)
    texts: Dict[str, str] = {}
    for (source, year), year_ids in wanted.items():
        root = f"{base.rstrip('/')}/{source}"
        with _open(f"{root}/issues/{source}-{year}-issues.jsonl.bz2") as fh:
            meta = load_issue_metadata(fh)
        files = expand_inputs([f"{root}/audios/{source}-{year}"])
        for item in iter_content_items(files, "audios", _open, meta):
            if item["id"] in year_ids:
                texts[item["id"]] = item["ft"]
    missing = [i for i in ids if i not in texts]
    if missing:
        log.warning("No text found for: %s", ", ".join(missing))
    return texts


def main(args: Optional[List[str]] = None) -> None:
    o = parse_arguments(args)
    setup_logging(o.log_level, None, logger=log)
    texts = load_texts(o.canonical_base, o.ids)
    if not texts:
        log.error("Nothing to report")
        sys.exit(1)

    from impresso_textqa_lm.scorer import CausalLMScorer

    scorer = CausalLMScorer(
        model_id=o.model, device=o.device, dtype=o.dtype,
        window_size=o.window_size, stride=o.stride,
    )
    items = []
    for ci_id in o.ids:
        if ci_id not in texts:
            continue
        source, year = split_id(ci_id)
        text = normalize_text(texts[ci_id])
        heur = compute_heuristics(text)
        prefix = build_prefix(o.medium, o.lm_lg, source, year)
        lm = scorer.score(text, return_windows=True, return_tokens=True, prefix=prefix or None)
        qa = calibrate_qa(heur, lm)
        log.info("%s qa=%.3f (%s) bpb=%.4f", ci_id, qa.qa_score, qa.qa_band, lm.bpb)
        items.append({
            "ci_id": ci_id, "medium": o.medium, **qa.to_dict(),
            "bpb": lm.bpb, "ppl": lm.ppl, "bpb_max_window": lm.bpb_max_window,
            "windows": lm.windows, "tokens": lm.tokens,
        })
    render_html_report(items, o.output)
    log.info("Wrote %s (%d items)", o.output, len(items))


if __name__ == "__main__":
    main()
