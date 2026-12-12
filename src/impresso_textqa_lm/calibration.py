"""Calibrated human-interpretable [0, 1] QA score, band, and diagnostic flags."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import List, Optional

from .heuristics import HeuristicMetrics
from .scorer import LMScores


@dataclass(frozen=True)
class CalibrationConfig:
    """Logistic calibration parameters and anomaly thresholds.

    Defaults are anchored for `croissantllm/CroissantLLMBase` on 1940-2010 French radio:
      - bpb ~ 0.60 -> ~0.95 (high)
      - bpb ~ 0.80 -> ~0.88 (high)
      - bpb ~ 1.25 ->  0.50 (medium/borderline)
      - bpb ~ 1.60 -> ~0.17 (low)
    """

    bpb_midpoint: float = 1.25
    steepness: float = 4.5
    high_threshold: float = 0.80
    medium_threshold: float = 0.50
    max_compression_ratio: float = 3.5
    min_distinct_3: float = 0.50
    localized_noise_bpb: float = 1.50


@dataclass
class QASummary:
    qa_score: float
    qa_band: str
    qa_flags: List[str]

    def to_dict(self) -> dict:
        return asdict(self)


def bpb_to_score(bpb: float, config: CalibrationConfig = CalibrationConfig()) -> float:
    """Map bits-per-byte to a smooth [0, 1] score (higher = better)."""
    if not math.isfinite(bpb):
        raise ValueError("BPB must be finite")
    z = max(min(config.steepness * (bpb - config.bpb_midpoint), 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(z))


def calibrate_qa(
    heur: HeuristicMetrics,
    lm: LMScores,
    config: Optional[CalibrationConfig] = None,
) -> QASummary:
    """Combine LM BPB with Tier 1 anti-hallucination/repetition guards."""
    if lm.num_tokens < 2:
        raise ValueError("Insufficient scored tokens")
    if not all(math.isfinite(x) for x in (lm.nll_mean, lm.nll_p90, lm.nll_std, lm.ppl)):
        raise ValueError("Non-finite LM metrics")
    if lm.bpb_max_window is not None and not math.isfinite(lm.bpb_max_window):
        raise ValueError("Non-finite diagnostic BPB")
    cfg = config or CalibrationConfig()
    score = bpb_to_score(lm.bpb, cfg)
    flags: List[str] = []

    if (
        heur.repeat_loop_flag
        or heur.compression_ratio > cfg.max_compression_ratio
        or heur.distinct_3 < cfg.min_distinct_3
    ):
        flags.append("repetition_loop")
        score *= 0.5

    if heur.hallucination_flag:
        flags.append("asr_boilerplate")
        score *= max(0.7, 1.0 - 0.1 * heur.hallucination_count)

    if lm.bpb_max_window is not None and lm.bpb_max_window > cfg.localized_noise_bpb:
        flags.append("localized_noise")

    score = round(max(0.0, min(1.0, score)), 3)
    if score >= cfg.high_threshold:
        band = "high"
    elif score >= cfg.medium_threshold:
        band = "medium"
    else:
        band = "low"

    return QASummary(qa_score=score, qa_band=band, qa_flags=flags)
