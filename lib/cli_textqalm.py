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

from impresso_textqa_lm.assessment import Assessor, ScoringConfig
from impresso_textqa_lm.canonical import (
    add_scoring_arguments,
    expand_inputs,
    iter_content_items,
    load_issue_metadata,
)

log = logging.getLogger(__name__)


def parse_arguments(args: list[str] | None = None) -> argparse.Namespace:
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
    p.add_argument(
        "--issue-file", help="Canonical issues file for the same year (for lg/tp)."
    )
    p.add_argument("--outfile", required=True)
    p.add_argument("--canonical-input-kind", default="audios", choices=["audios"])
    p.add_argument("--publish", help="Immutable S3 output URL for the cookbook")
    p.add_argument("--audio-stamp", help="Synced annual audio timestamp file")
    p.add_argument(
        "--run-id", default=None, help="Provenance id written as textqa_run_id."
    )
    add_scoring_arguments(p)
    p.add_argument(
        "--heuristics-only", action="store_true", help="Skip the LM (for tests)."
    )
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


def _open(path: str, mode: str = "r"):
    return smart_open(
        path, mode, encoding="utf-8", transport_params=get_transport_params(path)
    )


class TextQALMProcessor:
    def __init__(self, options: argparse.Namespace, scoring: ScoringConfig) -> None:
        self.o = options
        self.ts = get_timestamp()
        self.assessor = Assessor(scoring)
        self.stats = dict.fromkeys(
            (
                "extracted",
                "scored",
                "empty_text",
                "too_short",
                "other_lg",
                "heuristics_only",
                "insufficient_evidence",
            ),
            0,
        )

    def score_item(self, item: dict) -> dict:
        """Serialize the canonical subset of metrics, retaining every observed ID."""
        cfg = self.assessor.config
        result = self.assessor.assess(
            item["ft"],
            language=item.get("lg"),
            source=extract_newspaper_id(item["id"]),
            year=_year(item["id"]),
        )
        self.stats["extracted"] += 1
        record = {
            "id": item["id"],
            "ts": self.ts,
            "model_id": None if cfg.heuristics_only else cfg.model,
            "textqa_run_id": self.o.run_id,
            "lm_lg": cfg.lm_lg,
            "medium": cfg.medium,
            "qa_score": None,
            "qa_band": None,
            "qa_flags": [],
        }
        if heur := result.heuristics:
            record.update(
                num_words=heur.num_words,
                compression_ratio=heur.compression_ratio,
                distinct_3=heur.distinct_3,
                repeat_loop_flag=heur.repeat_loop_flag,
                hallucination_flag=heur.hallucination_flag,
            )
        if reason := result.skip_reason:
            record["skip_reason"] = reason
            self.stats["other_lg" if reason.startswith("issue_lg=") else reason] += 1
            return record

        lm = result.lm
        assert lm is not None and result.qa is not None
        record.update(result.qa.to_dict())
        record.update(
            bpb=lm.bpb,
            bpb_max_window=lm.bpb_max_window,
            ppl=lm.ppl,
            nll_mean=lm.nll_mean,
            nll_p90=lm.nll_p90,
            num_tokens=lm.num_tokens,
        )
        self.stats["scored"] += 1
        return record

    def run(self, publication=None) -> None:
        o = self.o
        files = expand_inputs(o.infile, yield_s3_objects)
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
                for item in iter_content_items(
                    files, o.canonical_input_kind, _open, issue_meta
                ):
                    record = self.score_item(item)
                    if record["qa_score"] is None and not record.get("skip_reason"):
                        raise ValueError(f"Unexplained missing score for {item['id']}")
                    out.write(
                        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                    )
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


def _year(ci_id: str) -> int | None:
    try:
        return int(extract_year(ci_id))
    except ValueError:
        return None


def main(args: list[str] | None = None) -> None:
    options = parse_arguments(args)
    scoring = ScoringConfig.from_args(options)
    publication = None
    if options.publish:
        setup_logging(options.log_level, None, logger=log)
        from textqalm_run import Publication, pin_revision

        scoring = pin_revision(scoring)
        publication = Publication(get_s3_client(), options, scoring)
        if publication.reusable():
            log.info("Reusing verified %s", options.publish)
            return
    setup_logging(options.log_level, options.log_file, logger=log)
    log.info("%s", options)
    if publication:
        log.info("Pinned model and tokenizer revision %s", scoring.revision)
    TextQALMProcessor(options, scoring).run(publication)
    if publication and options.log_file:
        for handler in log.handlers:
            if isinstance(handler, logging.FileHandler):
                handler.close()
        with open(options.log_file, "rb") as body:
            publication.client.put_object(
                Bucket=publication.bucket,
                Key=publication.key + ".log.gz",
                Body=body,
                IfNoneMatch="*",
            )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log.exception("Processing error")
        sys.exit(2)
