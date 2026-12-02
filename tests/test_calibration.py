from impresso_textqa_lm.calibration import bpb_to_score, calibrate_qa
from impresso_textqa_lm.heuristics import HeuristicMetrics
from impresso_textqa_lm.scorer import LMScores


def _heur(**overrides) -> HeuristicMetrics:
    base = dict(
        num_chars=1000,
        num_bytes=1020,
        num_words=180,
        compression_ratio=2.5,
        distinct_2=0.80,
        distinct_3=0.92,
        hallucination_flag=False,
        hallucination_count=0,
    )
    base.update(overrides)
    return HeuristicMetrics(**base)


def _lm(**overrides) -> LMScores:
    base = dict(
        model_id="croissantllm/CroissantLLMBase",
        num_tokens=200,
        bpb=0.75,
        ppl=14.0,
        nll_mean=2.6,
        nll_p90=6.0,
        nll_std=2.4,
        bpb_max_window=0.90,
        num_windows=4,
    )
    base.update(overrides)
    return LMScores(**base)


def test_bpb_to_score_monotonic():
    assert bpb_to_score(0.60) > 0.90
    assert abs(bpb_to_score(1.25) - 0.50) < 1e-6
    assert bpb_to_score(1.80) < 0.10


def test_clean_broadcast_scores_high():
    summary = calibrate_qa(_heur(), _lm(bpb=0.75, bpb_max_window=0.92))
    assert summary.qa_band == "high"
    assert summary.qa_score >= 0.85
    assert summary.qa_flags == []


def test_repetition_loop_penalized_despite_low_bpb():
    summary = calibrate_qa(
        _heur(compression_ratio=5.2, distinct_3=0.20),
        _lm(bpb=0.35, bpb_max_window=0.40),
    )
    assert "repetition_loop" in summary.qa_flags
    assert summary.qa_score <= 0.50
    assert summary.qa_band != "high"


def test_localized_noise_and_boilerplate_flags():
    summary = calibrate_qa(
        _heur(hallucination_flag=True, hallucination_count=1),
        _lm(bpb=0.95, bpb_max_window=1.75),
    )
    assert "asr_boilerplate" in summary.qa_flags
    assert "localized_noise" in summary.qa_flags
    assert summary.qa_band == "medium"
