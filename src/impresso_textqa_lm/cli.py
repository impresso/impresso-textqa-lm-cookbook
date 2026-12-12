"""Command-line interface for impresso-textqa-lm."""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import sys
from typing import Optional, Sequence

try:
    from smart_open import open as smart_open
except ImportError:  # pragma: no cover
    smart_open = open  # type: ignore[assignment]

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **kwargs):  # type: ignore[misc]
        return iterable

from .calibration import calibrate_qa
from .heuristics import compute_heuristics, normalize_text
from .io import iter_documents
from .prefix import MEDIA, build_prefix

log = logging.getLogger(__name__)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="impresso-textqa-lm",
        description="Reference-free QA for French ASR/VLM transcripts using causal LM BPB and heuristics.",
    )
    parser.add_argument(
        "-i",
        "--input",
        nargs="+",
        required=True,
        help="Input directory of .txt files, .txt file(s), or JSONL(.bz2/.gz) file(s).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output JSONL file (default: stdout).",
    )
    parser.add_argument(
        "-m",
        "--model",
        default="croissantllm/CroissantLLMBase",
        help="Hugging Face causal LM model ID (default: %(default)s).",
    )
    parser.add_argument(
        "--heuristics-only",
        action="store_true",
        help="Skip LM scoring and compute only fast Tier 1 CPU heuristics.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=512,
        help="Sliding window size in tokens (default: %(default)s).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=256,
        help="Sliding window stride in tokens (default: %(default)s).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Number of sliding windows scored per forward pass (default: %(default)s).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip ci_id values already present in --output and append new results.",
    )
    parser.add_argument(
        "--device",
        default=None,
        choices=["cuda", "mps", "cpu"],
        help="Force compute device (default: auto).",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["fp32", "fp16", "bf16"],
        help="Force model dtype (default: auto).",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=20,
        help="Skip documents shorter than this many words (default: %(default)s).",
    )
    parser.add_argument(
        "--no-fix-french-spacing",
        action="store_true",
        help="Disable detokenizing French apostrophe/hyphen spacing artifacts (e.g., \"d 'Avignon\").",
    )
    parser.add_argument(
        "--text-field",
        default="ft",
        help="Text field name for JSONL inputs (default: %(default)s).",
    )
    parser.add_argument(
        "--id-field",
        default="id",
        help="ID field name for JSONL inputs (default: %(default)s).",
    )
    parser.add_argument(
        "--glob",
        default="*.txt",
        help="Glob pattern when an input is a directory (default: %(default)s).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most N documents (useful for quick tests).",
    )
    parser.add_argument(
        "--medium",
        default="radio",
        choices=MEDIA,
        help="Medium for the unscored LM prefix; 'none' disables it (default: %(default)s).",
    )
    parser.add_argument(
        "--html",
        default=None,
        help="Optional path to write a standalone HTML heatmap + timeline visualization.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    scorer = None
    if not args.heuristics_only:
        from .scorer import CausalLMScorer, InsufficientEvidence

        log.info("Loading causal LM: %s", args.model)
        scorer = CausalLMScorer(
            model_id=args.model,
            device=args.device,
            dtype=args.dtype,
            window_size=args.window_size,
            stride=args.stride,
            batch_size=args.batch_size,
        )
        log.info(
            "Loaded %s on %s (%s, batch_size=%d)",
            args.model,
            scorer.device,
            scorer.dtype,
            scorer.batch_size,
        )

    existing_ids: set[str] = set()
    file_mode = "w"
    if args.resume and args.output:
        from pathlib import Path

        out_path = Path(args.output)
        if out_path.exists():
            with smart_open(args.output, "r", encoding="utf-8") as rf:
                for line in rf:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        existing_ids.add(str(json.loads(line)["ci_id"]))
                    except (ValueError, KeyError):
                        continue
            file_mode = "a"
            log.info("Resuming: found %d already-processed ci_id(s) in %s", len(existing_ids), args.output)

    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    out_fh = smart_open(args.output, file_mode, encoding="utf-8") if args.output else sys.stdout

    processed = 0
    skipped = 0
    skipped_existing = 0
    html_items = []
    try:
        docs = iter_documents(
            args.input,
            text_field=args.text_field,
            id_field=args.id_field,
            glob_pattern=args.glob,
        )
        for doc in tqdm(docs, desc="Scoring", disable=(args.output is None)):
            if args.limit is not None and processed >= args.limit:
                break
            if doc.ci_id in existing_ids:
                skipped_existing += 1
                continue

            clean_text = normalize_text(
                doc.text, fix_french_spacing=not args.no_fix_french_spacing
            )
            heur = compute_heuristics(clean_text)
            if heur.num_words < args.min_words:
                skipped += 1
                continue

            record = {
                "ci_id": doc.ci_id,
                "lg": doc.lg,
                "collection": doc.collection,
                "year": doc.year,
                "decade": doc.decade,
                **heur.to_dict(),
                "timestamp": timestamp,
            }
            if scorer is not None:
                prefix = build_prefix(args.medium, doc.lg, doc.collection, doc.year)
                try:
                    lm_scores = scorer.score(
                        clean_text,
                        return_windows=bool(args.html),
                        return_tokens=bool(args.html),
                        prefix=prefix or None,
                    )
                except InsufficientEvidence:
                    skipped += 1
                    log.info("Skipping %s (insufficient_evidence)", doc.ci_id)
                    continue
                qa_summary = calibrate_qa(heur, lm_scores)
                record.update(qa_summary.to_dict())
                if args.html:
                    html_items.append(
                        {
                            "ci_id": doc.ci_id,
                            **qa_summary.to_dict(),
                            "bpb": lm_scores.bpb,
                            "ppl": lm_scores.ppl,
                            "bpb_max_window": lm_scores.bpb_max_window,
                            "windows": lm_scores.windows,
                            "tokens": lm_scores.tokens,
                        }
                    )
                    lm_scores.windows = None
                    lm_scores.tokens = None
                record.update(lm_scores.to_dict())

            print(json.dumps(record, ensure_ascii=False), file=out_fh, flush=True)
            processed += 1
    finally:
        if args.output:
            out_fh.close()

    if args.html and html_items:
        from .visualize import render_html_report

        render_html_report(html_items, args.html)
        log.info("Wrote HTML visualization to %s", args.html)

    log.info(
        "Done: processed=%d, skipped_short=%d, skipped_existing=%d",
        processed,
        skipped,
        skipped_existing,
    )


if __name__ == "__main__":
    main()
