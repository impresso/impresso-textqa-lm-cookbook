"""Tier 2 1-pass causal LM scorer computing bits-per-byte (BPB) and windowed surprisal."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import List, Optional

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
    bpb_max_window: float
    num_windows: int
    windows: Optional[List[WindowScore]] = None
    tokens: Optional[List[TokenScore]] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["windows"] is None:
            d.pop("windows")
        if d["tokens"] is None:
            d.pop("tokens")
        return d


def resolve_device(device: Optional[str] = None) -> str:
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(device: str, dtype: Optional[str] = None) -> torch.dtype:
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


class CausalLMScorer:
    """Single-pass strided causal LM perplexity / bits-per-byte scorer."""

    def __init__(
        self,
        model_id: str = "croissantllm/CroissantLLMBase",
        device: Optional[str] = None,
        dtype: Optional[str] = None,
        window_size: int = 512,
        stride: int = 256,
        batch_size: int = 8,
    ) -> None:
        if stride <= 0 or stride > window_size:
            raise ValueError("stride must be in (0, window_size]")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.model_id = model_id
        self.device = resolve_device(device)
        self.dtype = resolve_dtype(self.device, dtype)
        self.window_size = window_size
        self.stride = stride
        self.batch_size = batch_size

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id or 0
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=self.dtype,
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def score(
        self,
        text: str,
        return_windows: bool = False,
        return_tokens: bool = False,
        prefix: Optional[str] = None,
    ) -> LMScores:
        """Compute token-level NLL, overall BPB/PPL, and worst-window BPB.

        If `prefix` is provided (e.g. broadcast title & date), it is used purely as
        unscored left context to eliminate cold-start bias on the opening tokens.
        """
        full_text = f"{prefix}{text}" if prefix else text
        prefix_char_len = len(prefix) if prefix else 0

        enc = self.tokenizer(
            full_text,
            return_tensors="pt",
            add_special_tokens=True,
            return_offsets_mapping=return_tokens or bool(prefix),
        )
        input_ids: torch.Tensor = enc["input_ids"]
        offsets = enc["offset_mapping"][0].tolist() if (return_tokens or prefix) else None
        seq_len = input_ids.size(1)

        # Find the first token index belonging to `text` (after `prefix`)
        start_score_idx = 0
        if prefix and offsets is not None:
            for idx, (_, char_end) in enumerate(offsets):
                if char_end > prefix_char_len:
                    start_score_idx = idx
                    break
            else:
                start_score_idx = seq_len

        if seq_len - start_score_idx < 2:
            return LMScores(
                model_id=self.model_id,
                num_tokens=max(seq_len - start_score_idx, 0),
                bpb=0.0,
                ppl=0.0,
                nll_mean=0.0,
                nll_p90=0.0,
                nll_std=0.0,
                bpb_max_window=0.0,
                num_windows=0,
                windows=[] if return_windows else None,
                tokens=[] if return_tokens else None,
            )

        # Collect all sliding windows for this document
        window_specs: List[tuple[int, int, int, int]] = []  # (win_idx, begin, end, target_len)
        prev_end = start_score_idx
        for win_idx, begin in enumerate(range(0, seq_len, self.stride)):
            end = min(begin + self.window_size, seq_len)
            target_len = end - prev_end
            if target_len <= 0:
                if end == seq_len:
                    break
                continue
            window_specs.append((win_idx, begin, end, target_len))
            prev_end = end
            if end == seq_len:
                break

        token_nlls: List[float] = []
        token_scores: List[TokenScore] = []
        window_bpbs: List[float] = []
        window_scores: List[WindowScore] = []
        pad_id = int(self.tokenizer.pad_token_id or 0)
        loss_fn = torch.nn.CrossEntropyLoss(reduction="none")

        # Score windows in mini-batches for high GPU/MPS throughput
        for b_start in range(0, len(window_specs), self.batch_size):
            batch_specs = window_specs[b_start : b_start + self.batch_size]
            max_len = max(end - begin for _, begin, end, _ in batch_specs)
            bsz = len(batch_specs)

            batch_ids = torch.full((bsz, max_len), pad_id, dtype=input_ids.dtype)
            attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
            for row, (_, begin, end, _) in enumerate(batch_specs):
                wlen = end - begin
                batch_ids[row, :wlen] = input_ids[0, begin:end]
                attn_mask[row, :wlen] = 1

            outputs = self.model(
                input_ids=batch_ids.to(self.device),
                attention_mask=attn_mask.to(self.device),
            )
            logits_batch = outputs.logits[:, :-1, :].float()  # [B, max_len-1, V]
            targets_batch = batch_ids[:, 1:].to(self.device)  # [B, max_len-1]

            for row, (win_idx, begin, end, target_len) in enumerate(batch_specs):
                wlen = end - begin
                nll_len = wlen - 1
                if nll_len <= 0:
                    continue
                nll = loss_fn(logits_batch[row, :nll_len, :], targets_batch[row, :nll_len])
                score_count = min(target_len, nll_len)
                new_nll = nll[-score_count:].cpu()
                new_nll_list = new_nll.tolist()
                token_nlls.extend(new_nll_list)

                scored_token_ids = input_ids[0, end - score_count : end].tolist()
                if return_tokens and offsets is not None:
                    start_tok_idx = end - score_count
                    prev_char_end = max(
                        prefix_char_len,
                        offsets[start_tok_idx - 1][1] if start_tok_idx > 0 else prefix_char_len,
                    )
                    if start_tok_idx == 1 and not prefix and offsets[0][1] > 0:
                        token_scores.append(TokenScore(text=full_text[0 : offsets[0][1]], nll=0.0))
                        prev_char_end = offsets[0][1]
                    for idx_offset, nll_val in enumerate(new_nll_list):
                        tok_idx = start_tok_idx + idx_offset
                        char_start, char_end = offsets[tok_idx]
                        slice_start = (
                            max(prefix_char_len, min(prev_char_end, char_start))
                            if char_end > char_start
                            else prev_char_end
                        )
                        tok_str = full_text[slice_start:char_end] if char_end > slice_start else ""
                        prev_char_end = max(prev_char_end, char_end)
                        if tok_str:
                            token_scores.append(TokenScore(text=tok_str, nll=round(nll_val, 3)))

                decoded_text = self.tokenizer.decode(scored_token_ids, skip_special_tokens=True)
                decoded_bytes = len(decoded_text.encode("utf-8"))
                if decoded_bytes > 0:
                    win_nll_sum = float(new_nll.sum().item())
                    win_bpb = win_nll_sum / (decoded_bytes * math.log(2.0))
                    win_ppl = math.exp(min(win_nll_sum / max(score_count, 1), 20.0))
                    window_bpbs.append(win_bpb)
                    if return_windows:
                        window_scores.append(
                            WindowScore(
                                window_idx=win_idx,
                                bpb=round(win_bpb, 4),
                                ppl=round(win_ppl, 3),
                                num_tokens=score_count,
                                text=decoded_text.strip(),
                            )
                        )

        nll_tensor = torch.tensor(token_nlls, dtype=torch.float32)
        total_nll = float(nll_tensor.sum().item())
        num_bytes = max(len(text.encode("utf-8")), 1)
        bpb = total_nll / (num_bytes * math.log(2.0))
        nll_mean = float(nll_tensor.mean().item())
        ppl = math.exp(min(nll_mean, 20.0))
        nll_p90 = float(torch.quantile(nll_tensor, 0.90).item())
        nll_std = float(nll_tensor.std(unbiased=False).item())
        bpb_max_window = max(window_bpbs) if window_bpbs else bpb

        return LMScores(
            model_id=self.model_id,
            num_tokens=len(token_nlls),
            bpb=round(bpb, 4),
            ppl=round(ppl, 3),
            nll_mean=round(nll_mean, 4),
            nll_p90=round(nll_p90, 4),
            nll_std=round(nll_std, 4),
            bpb_max_window=round(bpb_max_window, 4),
            num_windows=len(window_bpbs),
            windows=window_scores if return_windows else None,
            tokens=token_scores if return_tokens else None,
        )
