"""Tier 2 1-pass causal LM scorer computing bits-per-byte (BPB) and windowed surprisal."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class TokenScore:
    text: str
    nll: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class WindowScore:
    window_idx: int
    bpb: float
    ppl: float
    num_tokens: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LMScores:
    model_id: str
    num_tokens: int
    bpb: float
    ppl: float
    nll_mean: float
    nll_p90: float
    nll_std: float
    bpb_max_window: float | None
    num_windows: int
    windows: list[WindowScore] | None = None
    tokens: list[TokenScore] | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["windows"] is None:
            d.pop("windows")
        if d["tokens"] is None:
            d.pop("tokens")
        return d


def resolve_device(device: str | None = None) -> str:
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(device: str, dtype: str | None = None) -> torch.dtype:
    if dtype == "fp32":
        return torch.float32
    if dtype == "fp16":
        return torch.float16
    if dtype == "bf16":
        return torch.bfloat16
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        return torch.float16
    return torch.float32


class InsufficientEvidence(ValueError):
    """The target has too few tokens to support a quality estimate."""


DIAGNOSTIC_SIZE = 256
MIN_DIAGNOSTIC_TOKENS = 64


def encode_target(
    tokenizer, text: str, prefix: str
) -> tuple[list[int], int, list[int]]:
    """Return input IDs, first scored index and target-only character boundaries."""
    enc = tokenizer(text, return_offsets_mapping=True, return_special_tokens_mask=True)
    mask = enc["special_tokens_mask"]
    content = [i for i, special in enumerate(mask) if not special]
    if len(content) < 2:
        raise InsufficientEvidence("Need at least two transcript tokens")
    first, stop = content[0], content[-1] + 1
    if stop - first != len(content):
        raise ValueError("Unexpected special token inside transcript")
    # Keep the tokenizer's leading specials once and exclude any trailing EOS.
    context = enc["input_ids"][:first]
    if prefix:
        context += tokenizer(prefix, add_special_tokens=False)["input_ids"]
    if not context:
        bos = tokenizer.bos_token_id
        if bos is None:
            bos = tokenizer.eos_token_id
        if bos is None:
            raise ValueError(
                "Scoring the opening token requires a prefix or BOS/EOS token"
            )
        context = [bos]
    ends = [0]
    for start, end in enc["offset_mapping"][first:stop]:
        # Byte fallback can assign several tokens to one Unicode character.
        if not (0 <= start < end <= len(text) and end >= ends[-1]):
            raise ValueError("Invalid transcript token offsets")
        if text[ends[-1] : start].strip():
            raise ValueError("Tokenizer omitted transcript characters")
        ends.append(end)
    if text[ends[-1] :].strip():
        raise ValueError("Tokenizer truncated transcript")
    ends[-1] = len(text)
    return context + enc["input_ids"][first:stop], len(context), ends


def diagnostic_windows(
    text: str, ends: list[int], losses: list[float]
) -> list[WindowScore]:
    """Group losses without re-running inference or double-counting document loss."""
    n = len(losses)
    if n < MIN_DIAGNOSTIC_TOKENS:
        return []
    size = min(n, DIAGNOSTIC_SIZE)
    starts = list(range(0, n - size + 1, size))
    if starts[-1] != n - size:
        starts.append(n - size)
    windows = []
    for start in starts:
        stop = start + size
        # Expand a split character to include all of its byte-level losses.
        while start and ends[start] == ends[start + 1]:
            start -= 1
        while stop < n and ends[stop] == ends[stop + 1]:
            stop += 1
        span = text[ends[start] : ends[stop]]
        loss = math.fsum(losses[start:stop])
        windows.append(
            WindowScore(
                window_idx=len(windows),
                bpb=round(loss / (len(span.encode("utf-8")) * math.log(2)), 4),
                ppl=round(math.exp(min(loss / (stop - start), 20.0)), 3),
                num_tokens=stop - start,
                text=span,
            )
        )
    return windows


@dataclass(frozen=True)
class InferenceWindow:
    """Input interval [begin, end) with new predictions starting at target_start."""

    begin: int
    end: int
    target_start: int

    @property
    def prediction_slice(self) -> slice:
        # Logits at position i predict token i+1.
        return slice(self.target_start - self.begin - 1, self.end - self.begin - 1)


def validate_window_settings(window_size: int, stride: int) -> None:
    if window_size < 2 or not 0 < stride < window_size:
        raise ValueError("require window_size >= 2 and 0 < stride < window_size")


def plan_inference_windows(
    seq_len: int, target_start: int, window_size: int, stride: int
) -> list[InferenceWindow]:
    """Cover the target once, skipping windows that contain only context."""
    validate_window_settings(window_size, stride)
    if not 1 <= target_start <= seq_len:
        raise ValueError("Target must follow at least one context token")
    windows = []
    for begin in range(0, seq_len, stride):
        end = min(begin + window_size, seq_len)
        if end > target_start:
            windows.append(InferenceWindow(begin, end, target_start))
            target_start = end
        if end == seq_len:
            break
    return windows


def summarize_losses(
    model_id: str,
    text: str,
    ends: list[int],
    token_nlls: list[float],
    *,
    return_tokens: bool = False,
    return_windows: bool = False,
) -> LMScores:
    """Aggregate one natural-log loss per target token over the original UTF-8 bytes."""
    if len(token_nlls) != len(ends) - 1:
        raise RuntimeError("Incomplete transcript loss coverage")
    if not all(map(math.isfinite, token_nlls)):
        raise FloatingPointError("Non-finite transcript loss")
    window_scores = diagnostic_windows(text, ends, token_nlls)
    token_scores = None
    if return_tokens:
        token_scores = [
            TokenScore(text[a:b], round(loss, 3))
            for a, b, loss in zip(ends, ends[1:], token_nlls)
        ]

    nll_tensor = torch.tensor(token_nlls, dtype=torch.float64)
    total_nll = float(nll_tensor.sum().item())
    num_bytes = len(text.encode("utf-8"))
    bpb = total_nll / (num_bytes * math.log(2.0))
    nll_mean = float(nll_tensor.mean().item())
    ppl = math.exp(min(nll_mean, 20.0))
    nll_p90 = float(torch.quantile(nll_tensor, 0.90).item())
    nll_std = float(nll_tensor.std(unbiased=False).item())

    return LMScores(
        model_id=model_id,
        num_tokens=len(token_nlls),
        bpb=round(bpb, 4),
        ppl=round(ppl, 3),
        nll_mean=round(nll_mean, 4),
        nll_p90=round(nll_p90, 4),
        nll_std=round(nll_std, 4),
        bpb_max_window=max((w.bpb for w in window_scores), default=None),
        num_windows=len(window_scores),
        windows=window_scores if return_windows else None,
        tokens=token_scores,
    )


class CausalLMScorer:
    """Single-pass strided causal LM perplexity / bits-per-byte scorer."""

    def __init__(
        self,
        model_id: str = "croissantllm/CroissantLLMBase",
        device: str | None = None,
        dtype: str | None = None,
        window_size: int = 512,
        stride: int = 256,
        batch_size: int = 8,
        revision: str | None = None,
    ) -> None:
        validate_window_settings(window_size, stride)
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.model_id = model_id
        self.device = resolve_device(device)
        self.dtype = resolve_dtype(self.device, dtype)
        self.window_size = window_size
        self.stride = stride
        self.batch_size = batch_size

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id or 0
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=self.dtype,
            revision=revision,
        ).to(self.device)
        self.model.eval()

    def score(
        self,
        text: str,
        return_windows: bool = False,
        return_tokens: bool = False,
        prefix: str | None = None,
    ) -> LMScores:
        """Compute token-level NLL, overall BPB/PPL, and worst-window BPB.

        If `prefix` is provided (e.g. broadcast title & date), it is used purely as
        unscored left context to eliminate cold-start bias on the opening tokens.
        """
        ids, start_score_idx, ends = encode_target(self.tokenizer, text, prefix or "")
        windows = plan_inference_windows(
            len(ids), start_score_idx, self.window_size, self.stride
        )
        losses = self.compute_token_losses(ids, windows)
        return summarize_losses(
            self.model_id,
            text,
            ends,
            losses,
            return_tokens=return_tokens,
            return_windows=return_windows,
        )

    @torch.inference_mode()
    def compute_token_losses(
        self, ids: list[int], windows: list[InferenceWindow]
    ) -> list[float]:
        """Run padded batches and retain only new predictions, in transcript order."""
        input_ids = torch.tensor(ids, dtype=torch.long)
        token_nlls: list[float] = []
        pad_id = int(self.tokenizer.pad_token_id or 0)
        loss_fn = torch.nn.CrossEntropyLoss(reduction="none")

        # Score windows in mini-batches for high GPU/MPS throughput
        for b_start in range(0, len(windows), self.batch_size):
            batch_specs = windows[b_start : b_start + self.batch_size]
            max_len = max(w.end - w.begin for w in batch_specs)
            bsz = len(batch_specs)

            batch_ids = torch.full((bsz, max_len), pad_id, dtype=input_ids.dtype)
            attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
            for row, window in enumerate(batch_specs):
                wlen = window.end - window.begin
                batch_ids[row, :wlen] = input_ids[window.begin : window.end]
                attn_mask[row, :wlen] = 1

            outputs = self.model(
                input_ids=batch_ids.to(self.device),
                attention_mask=attn_mask.to(self.device),
            )
            logits_batch = outputs.logits[:, :-1, :].float()  # [B, max_len-1, V]
            targets_batch = batch_ids[:, 1:].to(self.device)  # [B, max_len-1]

            for row, window in enumerate(batch_specs):
                positions = window.prediction_slice
                nll = loss_fn(
                    logits_batch[row, positions], targets_batch[row, positions]
                )
                token_nlls.extend(nll.cpu().tolist())
        return token_nlls
