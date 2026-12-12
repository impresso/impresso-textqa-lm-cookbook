"""Transcript eligibility and scoring shared by collection, report and local workflows."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from .calibration import QASummary, calibrate_qa
from .heuristics import HeuristicMetrics, compute_heuristics, normalize_text
from .prefix import build_prefix
from .scorer import CausalLMScorer, InsufficientEvidence, LMScores


@dataclass(frozen=True)
class ScoringConfig:
    """An explicit LM language filters canonical items. Local files use their own language."""

    model: str = "croissantllm/CroissantLLMBase"
    revision: str | None = None
    device: str | None = None
    dtype: str | None = None
    window_size: int = 512
    stride: int = 256
    batch_size: int = 8
    medium: str = "radio"
    lm_lg: str | None = None
    min_words: int = 20
    fix_french_spacing: bool = True
    heuristics_only: bool = False

    @classmethod
    def from_args(cls, args) -> ScoringConfig:
        return cls(
            model=args.model,
            revision=getattr(args, "revision", None),
            device=args.device,
            dtype=args.dtype,
            window_size=args.window_size,
            stride=args.stride,
            batch_size=args.batch_size,
            medium=args.medium,
            lm_lg=getattr(args, "lm_lg", None),
            min_words=args.min_words,
            fix_french_spacing=not getattr(args, "no_fix_french_spacing", False),
            heuristics_only=getattr(args, "heuristics_only", False),
        )


@dataclass(frozen=True)
class Assessment:
    heuristics: HeuristicMetrics | None = None
    lm: LMScores | None = None
    qa: QASummary | None = None
    skip_reason: str | None = None


class Assessor:
    def __init__(self, config: ScoringConfig):
        self.config = config

    @cached_property
    def scorer(self) -> CausalLMScorer:
        """Share one model across items. Collection and report jobs load it on demand."""
        cfg = self.config
        return CausalLMScorer(
            model_id=cfg.model,
            revision=cfg.revision,
            device=cfg.device,
            dtype=cfg.dtype,
            window_size=cfg.window_size,
            stride=cfg.stride,
            batch_size=cfg.batch_size,
        )

    def assess(
        self,
        text: str,
        *,
        language: str | None,
        source: str | None,
        year: int | None,
        diagnostics: bool = False,
    ) -> Assessment:
        cfg = self.config
        if cfg.lm_lg is not None:
            if not text.strip():
                return Assessment(skip_reason="empty_text")
            if language and cfg.lm_lg and language != cfg.lm_lg:
                return Assessment(skip_reason=f"issue_lg={language}")
            language = cfg.lm_lg

        clean = normalize_text(text, fix_french_spacing=cfg.fix_french_spacing)
        heur = compute_heuristics(clean)
        if heur.num_words < cfg.min_words:
            return Assessment(heur, skip_reason="too_short")
        if cfg.heuristics_only:
            return Assessment(heur, skip_reason="heuristics_only")

        prefix = build_prefix(cfg.medium, language, source, year)
        try:
            lm = self.scorer.score(
                clean,
                prefix=prefix or None,
                return_windows=diagnostics,
                return_tokens=diagnostics,
            )
        except InsufficientEvidence:
            return Assessment(heur, skip_reason="insufficient_evidence")
        return Assessment(heur, lm, calibrate_qa(heur, lm))
