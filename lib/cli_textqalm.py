#!/usr/bin/env python3
"""Cookbook CLI: score canonical radio content items with a causal LM (textqa).

Reads one newspaper-year of canonical audio records (an S3 prefix such as
s3://BUCKET/PROVIDER/SOURCE/audios/SOURCE-YEAR, or local .jsonl.bz2 files) plus the
matching canonical issues file. Writes one JSON line per content item, keyed by
`id`, for consolidated canonical to merge (see `--textqa-input` there).

Output line:
    {"id", "ts", "model_id", "textqa_run_id", "lm_lg", "medium",
     "qa_score", "qa_band", "qa_flags", "bpb", "bpb_max_window", "ppl",
     "nll_mean", "nll_p90", "num_tokens", "num_words", "compression_ratio",
     "distinct_3", "repeat_loop_flag", "hallucination_flag"}

Items shorter than --min-words, and items whose language is not --lm-lg (when the
issue metadata gives one), get a line with `qa_score: null` and a `skip_reason`, so
consolidation can tell "not scored" from "missing".

Example:
    python lib/cli_textqalm.py \
        --infile s3://112-canonical-final/RTS/ana_media/audios/ana_media-1975 \
        --issue-file s3://112-canonical-final/RTS/ana_media/issues/ana_media-1975-issues.jsonl.bz2 \
        --outfile ana_media-1975.jsonl.bz2 --lm-lg fr --medium radio
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable, List, Optional

from impresso_cookbook import (  # type: ignore
    extract_newspaper_id,
    extract_year,
    get_s3_client,
    get_timestamp,
    get_transport_params,
    setup_logging,
    yield_s3_objects,
)
from smart_open import open as smart_open  # type: ignore

from impresso_textqa_lm.calibration import calibrate_qa
from impresso_textqa_lm.canonical import iter_content_items, load_issue_metadata
from impresso_textqa_lm.heuristics import compute_heuristics, normalize_text
from impresso_textqa_lm.prefix import MEDIA, build_prefix
from impresso_textqa_lm.scorer import InsufficientEvidence

log = logging.getLogger(__name__)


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


def parse_arguments(args: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--log-file", help="Write log to FILE (local or s3://)")
    p.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    p.add_argument(
        "--infile",
        nargs="+",
        required=True,
        help="S3 prefix of a canonical audios year directory, or audio .jsonl.bz2 file(s).",
    )
    p.add_argument("--issue-file", help="Canonical issues file for the same year (for lg/tp).")
    p.add_argument("--outfile", required=True)
    p.add_argument("--canonical-input-kind", default="audios", choices=["audios"])
    p.add_argument("--publish", help="Immutable S3 output URL for the cookbook")
    p.add_argument("--audio-stamp", help="Synced annual audio timestamp file")
    p.add_argument("--run-id", default=None, help="Provenance id written as textqa_run_id.")
    add_scoring_arguments(p)
    p.add_argument("--heuristics-only", action="store_true", help="Skip the LM (for tests).")
    o = p.parse_args(args)
    if o.outfile.startswith("s3://"):
        if o.publish:
            p.error("--outfile must be local when using --publish")
        o.publish = o.outfile
    if o.publish:
        if o.heuristics_only:
            p.error("--heuristics-only is limited to local output")
        if o.log_file and o.log_file.startswith("s3://"):
            p.error("Use a local log file for staged publication")
        if not (o.run_id and o.audio_stamp and o.issue_file):
            p.error("Publishing requires --run-id, --audio-stamp and --issue-file")
    return o


def expand_inputs(infiles: Iterable[str]) -> List[str]:
    """Expand S3 prefixes (not ending in .jsonl.bz2) into their .jsonl.bz2 objects."""
    files: List[str] = []
    for inp in infiles:
        if inp.startswith("s3://") and not inp.endswith(".jsonl.bz2"):
            bucket, _, prefix = inp[5:].partition("/")
            found = sorted(
                f"s3://{bucket}/{key}"
                for key in yield_s3_objects(bucket, prefix.rstrip("/") + "/")
                if key.endswith(".jsonl.bz2")
            )
            if not found:
                raise FileNotFoundError(f"No .jsonl.bz2 files under {inp}")
            files.extend(found)
        else:
            files.append(inp)
    return files


def _open(path: str, mode: str = "r"):
    return smart_open(path, mode, encoding="utf-8", transport_params=get_transport_params(path))


class TextQALMProcessor:
    def __init__(self, options: argparse.Namespace) -> None:
        self.o = options
        self.ts = get_timestamp()
        self.scorer = None
        self.stats = dict.fromkeys(("extracted", "scored", "empty_text", "too_short",
                                    "other_lg", "heuristics_only", "insufficient_evidence"), 0)

    def load_scorer(self):
        options = self.o
        if not options.heuristics_only and self.scorer is None:
            from impresso_textqa_lm.scorer import CausalLMScorer

            self.scorer = CausalLMScorer(
                model_id=options.model,
                revision=options.revision,
                device=options.device,
                dtype=options.dtype,
                window_size=options.window_size,
                stride=options.stride,
                batch_size=options.batch_size,
            )
            log.info("Loaded %s on %s (%s)", options.model, self.scorer.device, self.scorer.dtype)

    def score_item(self, item: dict, *, diagnostics: bool = False) -> dict:
        o = self.o
        self.stats["extracted"] += 1
        record = {
            "id": item["id"],
            "ts": self.ts,
            "model_id": None if o.heuristics_only else o.model,
            "textqa_run_id": o.run_id,
            "lm_lg": o.lm_lg,
            "medium": o.medium,
            "qa_score": None,
            "qa_band": None,
            "qa_flags": [],
        }
        if not item["ft"].strip():
            self.stats["empty_text"] += 1
            record["skip_reason"] = "empty_text"
            return record
        if item.get("lg") and o.lm_lg and item["lg"] != o.lm_lg:
            self.stats["other_lg"] += 1
            record["skip_reason"] = f"issue_lg={item['lg']}"
            return record

        text = normalize_text(item["ft"])
        heur = compute_heuristics(text)
        record.update(
            num_words=heur.num_words,
            compression_ratio=heur.compression_ratio,
            distinct_3=heur.distinct_3,
            repeat_loop_flag=heur.repeat_loop_flag,
            hallucination_flag=heur.hallucination_flag,
        )
        if heur.num_words < o.min_words:
            self.stats["too_short"] += 1
            record["skip_reason"] = "too_short"
            return record
        if o.heuristics_only:
            self.stats["heuristics_only"] += 1
            record["skip_reason"] = "heuristics_only"
            return record
        self.load_scorer()

        prefix = build_prefix(
            o.medium, o.lm_lg, extract_newspaper_id(item["id"]), _year(item["id"])
        )
        try:
            lm = self.scorer.score(
                text, prefix=prefix or None, return_windows=diagnostics, return_tokens=diagnostics
            )
        except InsufficientEvidence:
            self.stats["insufficient_evidence"] += 1
            record["skip_reason"] = "insufficient_evidence"
            return record
        qa = calibrate_qa(heur, lm)
        record.update(
            qa_score=qa.qa_score,
            qa_band=qa.qa_band,
            qa_flags=qa.qa_flags,
            bpb=lm.bpb,
            bpb_max_window=lm.bpb_max_window,
            ppl=lm.ppl,
            nll_mean=lm.nll_mean,
            nll_p90=lm.nll_p90,
            num_tokens=lm.num_tokens,
        )
        if diagnostics:
            record.update(windows=lm.windows, tokens=lm.tokens)
        self.stats["scored"] += 1
        return record

    def run(self, publication=None) -> None:
        o = self.o
        files = expand_inputs(o.infile)
        issue_meta = {}
        if o.issue_file:
            with _open(o.issue_file) as fh:
                issue_meta = load_issue_metadata(fh)
            log.info("Loaded issue metadata for %d content items", len(issue_meta))
        log.info("Scoring %d canonical %s file(s)", len(files), o.canonical_input_kind)
        target = Path(o.outfile)
        remote_only = o.outfile.startswith("s3://")
        with TemporaryDirectory(dir=None if remote_only else target.parent) as tmp:
            staged = Path(tmp) / target.name
            with _open(str(staged), "w") as out:
                for item in iter_content_items(files, o.canonical_input_kind, _open, issue_meta):
                    record = self.score_item(item)
                    if record["qa_score"] is None and not record.get("skip_reason"):
                        raise ValueError(f"Unexplained missing score for {item['id']}")
                    out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            for key, value in self.stats.items():
                log.info("STATS-%s\t%d", key.upper(), value)
            if not self.stats["extracted"]:
                raise ValueError("No content items extracted from canonical input")
            if publication:
                with _open(str(staged)) as check:
                    if sum(1 for _ in check) != self.stats["extracted"]:
                        raise ValueError("Incomplete staged output")
                publication.publish(staged, self.ts)
            if not remote_only:
                staged.replace(target)


def _year(ci_id: str) -> Optional[int]:
    try:
        return int(extract_year(ci_id))
    except ValueError:
        return None


def main(args: Optional[List[str]] = None) -> None:
    options = parse_arguments(args)
    publication = None
    if options.publish:
        setup_logging(options.log_level, None, logger=log)
        from textqalm_run import Publication

        publication = Publication(get_s3_client(), options)
        if publication.reusable():
            log.info("Reusing verified %s", options.publish)
            return
    setup_logging(options.log_level, options.log_file, logger=log)
    log.info("%s", options)
    TextQALMProcessor(options).run(publication)
    if publication and options.log_file:
        for handler in log.handlers:
            if isinstance(handler, logging.FileHandler):
                handler.close()
        with open(options.log_file, "rb") as body:
            publication.client.put_object(Bucket=publication.bucket, Key=publication.key + ".log.gz",
                                          Body=body, IfNoneMatch="*")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log.error("Processing error: %s", e, exc_info=True)
        sys.exit(2)
