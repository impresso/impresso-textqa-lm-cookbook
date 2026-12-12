#!/usr/bin/env python3
"""Generate a Markdown report sampling the most probable and most improbable segments."""

from __future__ import annotations

import argparse
import collections
import random
from pathlib import Path
from typing import Dict, List

from impresso_textqa_lm.heuristics import compute_heuristics, normalize_text
from impresso_textqa_lm.io import Document, iter_documents
from impresso_textqa_lm.scorer import (
    DIAGNOSTIC_SIZE,
    CausalLMScorer,
    InsufficientEvidence,
)


def sample_by_decade(docs: List[Document], per_decade: int, seed: int) -> List[Document]:
    rng = random.Random(seed)
    by_decade: Dict[int, List[Document]] = collections.defaultdict(list)
    for d in docs:
        if d.decade is not None and 1940 <= d.decade <= 2010:
            by_decade[d.decade].append(d)
    sampled: List[Document] = []
    for dec in sorted(by_decade):
        pool = by_decade[dec]
        rng.shuffle(pool)
        sampled.extend(pool[:per_decade])
    return sampled


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample very probable and very improbable segments.")
    parser.add_argument("--input", required=True, help="Directory of radio .txt transcripts")
    parser.add_argument("--output", default="outputs/segment_report.md", help="Output Markdown path")
    parser.add_argument("--model", default="croissantllm/CroissantLLMBase")
    parser.add_argument("--per-decade", type=int, default=2, help="Transcripts to sample per decade")
    parser.add_argument("--window-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8, help="Number of extreme segments per tail")
    parser.add_argument("--min-window-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    all_docs = list(iter_documents([args.input]))
    docs = sample_by_decade(all_docs, per_decade=args.per_decade, seed=args.seed)
    print(f"Sampled {len(docs)} transcripts across decades from {len(all_docs)} total files.")

    scorer = CausalLMScorer(
        model_id=args.model,
        window_size=args.window_size,
        stride=args.stride,
    )

    doc_rows = []
    segments = []
    for doc in docs:
        clean = normalize_text(doc.text, fix_french_spacing=True)
        heur = compute_heuristics(clean)
        if heur.num_words < 20:
            continue
        try:
            lm = scorer.score(clean, return_windows=True)
        except InsufficientEvidence:
            continue
        doc_rows.append((doc, heur, lm))
        for w in lm.windows or []:
            if w.num_tokens >= args.min_window_tokens:
                segments.append(
                    {
                        "ci_id": doc.ci_id,
                        "collection": doc.collection,
                        "year": doc.year,
                        "decade": doc.decade,
                        "window_idx": w.window_idx,
                        "bpb": w.bpb,
                        "ppl": w.ppl,
                        "num_tokens": w.num_tokens,
                        "text": w.text,
                    }
                )

    segments_by_bpb = sorted(segments, key=lambda s: s["bpb"])
    most_probable = segments_by_bpb[: args.top_k]
    most_improbable = list(reversed(segments_by_bpb[-args.top_k :]))

    lines: List[str] = [
        "# Historical Radio ASR QA — Extreme Segment Report",
        "",
        f"- **Model**: `{args.model}` (device: `{scorer.device}`, dtype: `{scorer.dtype}`)",
        f"- **Inference window**: `{args.window_size}` tokens (stride `{args.stride}`, diagnostic size {DIAGNOSTIC_SIZE}, min scored tokens `{args.min_window_tokens}`)",
        f"- **Sample**: {len(doc_rows)} transcripts ({args.per_decade}/decade, 1940–2010), {len(segments)} scored segments",
        "",
        "## Sampled Transcripts Overview",
        "",
        "| `ci_id` | Decade | Words | `bpb` | `ppl` | `bpb_max_window` | `compression_ratio` | Hallucination |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for doc, heur, lm in doc_rows:
        maximum = "n/a" if lm.bpb_max_window is None else f"{lm.bpb_max_window:.4f}"
        lines.append(
            f"| `{doc.ci_id}` | {doc.decade}s | {heur.num_words} | {lm.bpb:.4f} | {lm.ppl:.2f} "
            f"| {maximum} | {heur.compression_ratio:.2f} | `{heur.hallucination_flag}` |"
        )

    lines += [
        "",
        f"## Top {len(most_probable)} Most Probable Segments (Lowest BPB)",
        "",
        "> Watch for the **low-perplexity trap**: very low BPB can indicate either clean, formulaic broadcast speech *or* ASR repetition/boilerplate hallucinations.",
        "",
    ]
    for rank, seg in enumerate(most_probable, start=1):
        lines += [
            f"### #{rank} — `{seg['ci_id']}` ({seg['year']}, win {seg['window_idx']}) | BPB `{seg['bpb']:.4f}` | PPL `{seg['ppl']:.2f}`",
            "",
            f"> {seg['text']}",
            "",
        ]

    lines += [
        f"## Top {len(most_improbable)} Most Improbable Segments (Highest BPB)",
        "",
        "> High BPB surfaces ASR gibberish, phonetic drift, heavy static/fragmentation, or dense historical proper nouns / code-switching.",
        "",
    ]
    for rank, seg in enumerate(most_improbable, start=1):
        lines += [
            f"### #{rank} — `{seg['ci_id']}` ({seg['year']}, win {seg['window_idx']}) | BPB `{seg['bpb']:.4f}` | PPL `{seg['ppl']:.2f}`",
            "",
            f"> {seg['text']}",
            "",
        ]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote report to {out_path}")


if __name__ == "__main__":
    main()
