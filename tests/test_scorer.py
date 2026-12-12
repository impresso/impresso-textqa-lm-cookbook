"""Exercise inference, shifting, padding and diagnostics without downloading weights."""

import itertools
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer

from impresso_textqa_lm import scorer
from impresso_textqa_lm.prefix import build_prefix


class CharacterTokenizer:
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2

    def __call__(self, text, add_special_tokens=True, **kwargs):
        ids = [ord(c) for c in text]
        offsets = [(i, i + 1) for i in range(len(text))]
        mask = [0] * len(ids)
        if add_special_tokens:
            ids = [1, *ids, 2]
            offsets = [(0, 0), *offsets, (0, 0)]
            mask = [1, *mask, 1]
        return {
            "input_ids": ids,
            "offset_mapping": offsets,
            "special_tokens_mask": mask,
        }


class TinyLM(torch.nn.Module):
    """Predict 'a' strongly after 'a', uniform probabilities elsewhere."""

    def __init__(self):
        super().__init__()
        self.boost = 15.0

    def forward(self, input_ids, attention_mask):
        logits = torch.zeros(*input_ids.shape, 256)
        logits[..., ord("a")] = torch.where(input_ids == ord("a"), self.boost, 0.0)
        return SimpleNamespace(logits=logits)


@pytest.fixture
def make_scorer(monkeypatch):
    monkeypatch.setattr(
        scorer.AutoTokenizer, "from_pretrained", lambda *a, **k: CharacterTokenizer()
    )
    monkeypatch.setattr(
        scorer.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: TinyLM()
    )
    return lambda **kwargs: scorer.CausalLMScorer(device="cpu", **kwargs)


@pytest.mark.parametrize("window_size,stride", [(1, 1), (8, 8), (8, 9), (8, 0)])
def test_invalid_windows(make_scorer, window_size, stride):
    with pytest.raises(ValueError):
        make_scorer(window_size=window_size, stride=stride)


@pytest.mark.parametrize("prefix", ["", "a", "very long prefix ending in a"])
def test_each_target_once_with_exact_bytes(make_scorer, prefix):
    text = "baé!! abcd ab ab abca"
    results = []
    for batch in (1, 4):
        lm = make_scorer(window_size=8, stride=7, batch_size=batch)
        result = lm.score(text, prefix=prefix, return_tokens=True, return_windows=True)
        results.append(result)
        expected = [
            math.log(math.exp(15) + 255) - (15 if ch == "a" else 0)
            if prev == "a"
            else math.log(256)
            for prev, ch in zip((prefix[-1:] or "\x01") + text, text)
        ]
        assert result.num_tokens == len(text)
        assert [t.text for t in result.tokens] == list(text)
        assert [t.nll for t in result.tokens] == pytest.approx(expected, abs=0.00051)
        assert result.bpb == pytest.approx(
            sum(expected) / math.log(2) / len(text.encode()), abs=0.000051
        )
        assert result.bpb_max_window is None and result.windows == []
    assert results[0] == results[1]


def test_tail_is_full_and_independent_of_inference_stride(make_scorer):
    text = "a" * 511 + "?"
    results = [
        make_scorer(stride=stride).score(text, return_windows=True)
        for stride in (128, 256)
    ]
    assert results[0] == results[1]
    assert results[0].bpb_max_window < 0.1
    noisy = make_scorer().score("a" * 513 + "?" * 100, return_windows=True)
    assert [w.num_tokens for w in noisy.windows] == [256, 256, 256]
    assert noisy.windows[-1].text == "a" * 156 + "?" * 100
    assert noisy.bpb_max_window == noisy.windows[-1].bpb > 1.5
    assert noisy.bpb < 1.5


def test_minimum_diagnostic_evidence(make_scorer):
    lm = make_scorer()
    assert lm.score("é" * 63).num_windows == 0
    result = lm.score("é" * 64, return_windows=True)
    assert result.num_windows == 1
    assert result.windows[0].bpb == result.bpb == 4.0


@pytest.mark.parametrize("text", ["", "a"])
def test_insufficient_evidence(make_scorer, text):
    with pytest.raises(scorer.InsufficientEvidence):
        make_scorer().score(text, prefix="context")


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_bad_inference_is_fatal(make_scorer, value):
    lm = make_scorer()
    lm.model.boost = value
    with pytest.raises(FloatingPointError):
        lm.score("aaa")


def test_cached_croissant_boundaries():
    cache = Path(__file__).resolve().parents[1] / "hf.d" / "hub"
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            "croissantllm/CroissantLLMBase", cache_dir=str(cache), local_files_only=True
        )
    except OSError:
        pytest.skip("Croissant tokenizer not cached locally")
    prefix = build_prefix("radio", "fr", "j_midi", 1940)
    for text in (
        "Bonjour à tous.",
        "Le Conseil fédéral",
        " Il est midi !",
        "Été, déjà ?",
    ):
        target = tokenizer(text, add_special_tokens=False)["input_ids"]
        for context in ("", prefix):
            ids, start, ends = scorer.encode_target(tokenizer, text, context)
            assert ids[:start] == tokenizer(context)["input_ids"]
            assert ids[start:] == target
            assert ends[-1] == len(text)
            assert len(ends) == len(target) + 1
            assert sum(
                len(text[a:b].encode()) for a, b in itertools.pairwise(ends)
            ) == len(text.encode())


def test_omitted_target_characters_fail():
    with pytest.raises(ValueError, match="truncated"):
        scorer.encode_target(
            lambda text, **kw: CharacterTokenizer()(text[:-1]), "été!", ""
        )


def test_byte_fallback_keeps_split_character_together():
    text = "a" * 255 + "é" + "b" * 255
    ends = [*range(257), 256, *range(257, 512)]
    windows = scorer.diagnostic_windows(text, ends, [math.log(2)] * 512)
    assert [w.num_tokens for w in windows] == [257, 257]
    assert [w.text for w in windows] == [text[:256], text[255:]]
    assert [w.bpb for w in windows] == [1.0, 1.0]


@pytest.mark.parametrize(
    "length,first,size,stride",
    [(2, 1, 2, 1), (8, 1, 8, 4), (21, 3, 8, 7), (513, 20, 512, 256), (44, 30, 8, 4)],
)
def test_inference_plan_covers_target_once(length, first, size, stride):
    windows = scorer.plan_inference_windows(length, first, size, stride)
    predictions = []
    for window in windows:
        assert window.begin < window.target_start < window.end <= length
        assert window.end - window.begin <= size
        shifted_targets = range(window.begin + 1, window.end)
        predictions.extend(shifted_targets[window.prediction_slice])
    assert predictions == list(range(first, length))


def test_loss_summary_needs_no_model():
    losses = [math.log(2), math.log(4)]
    summary = scorer.summarize_losses(
        "test", "aé", [0, 1, 2], losses, return_tokens=True
    )
    assert summary.bpb == 1
    assert summary.ppl == pytest.approx(math.sqrt(8), abs=0.001)
    assert [token.text for token in summary.tokens] == ["a", "é"]
    with pytest.raises(RuntimeError, match="coverage"):
        scorer.summarize_losses("test", "aé", [0, 1, 2], losses[:1])
