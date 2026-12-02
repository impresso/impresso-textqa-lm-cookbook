"""Tier 1 fast CPU heuristics for ASR/VLM quality assessment (French-focused)."""

from __future__ import annotations

import re
import unicodedata
import zlib
from dataclasses import asdict, dataclass
from typing import List

# Known French Whisper/ASR silence & music hallucination patterns.
FR_HALLUCINATION_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"sous-?titr(?:age|es)\s+(?:st['’]?\s*501|soci[eé]t[eé]\s+radio-?canada)", re.IGNORECASE),
    re.compile(r"sous-?titres?\s+r[eé]alis[eé]s?\s+par\s+la\s+communaut[eé]\s+d['’]amara", re.IGNORECASE),
    re.compile(r"merci\s+d['’]avoir\s+regard[eé]\s+(?:cette\s+vid[eé]o|jusqu['’]au\s+bout)", re.IGNORECASE),
    re.compile(r"n['’]oubliez\s+pas\s+de\s+vous\s+abonner", re.IGNORECASE),
    re.compile(r"\bamara\.org\b", re.IGNORECASE),
]

# Detokenization patterns for Impresso-style spacing artifacts:
# - space before or after apostrophe: "d 'Avignon", "d' accorder"
# - space before hyphen: "n 'est -ce pas"
# - space before comma/period: "Japon , 600 ... ."
_RE_FR_APOSTROPHE = re.compile(r"([A-Za-zÀ-ÖØ-öø-ÿ])\s*(['’])\s*(?=[A-Za-zÀ-ÖØ-öø-ÿ])")
_RE_FR_HYPHEN = re.compile(r"([A-Za-zÀ-ÖØ-öø-ÿ])\s+-(?=[A-Za-zÀ-ÖØ-öø-ÿ])")
_RE_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,\.])")
_RE_WHITESPACE = re.compile(r"\s+")
_RE_WORDS = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:['’\-][A-Za-zÀ-ÖØ-öø-ÿ0-9]+)*")
# Any 2-8 word phrase occurring 3+ times consecutively (e.g., "du Champ de oiseaux" x4).
_RE_CONTIGUOUS_REPEAT = re.compile(
    r"\b([A-Za-zÀ-ÖØ-öø-ÿ0-9']+(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ0-9']+){1,7})(?:\s+\1){2,}\b",
    re.IGNORECASE,
)


def normalize_text(text: str, fix_french_spacing: bool = True) -> str:
    """Normalize Unicode, unify typographic apostrophes, and optionally fix French spacing."""
    text = unicodedata.normalize("NFKC", text).replace("’", "'")
    if fix_french_spacing:
        text = _RE_FR_APOSTROPHE.sub(r"\1\2", text)
        text = _RE_FR_HYPHEN.sub(r"\1-", text)
        text = _RE_SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _RE_WHITESPACE.sub(" ", text).strip()
    return text


def compression_ratio(text: str) -> float:
    """Compute zlib compression ratio (raw_bytes / compressed_bytes).

    Higher values indicate more repetitive text (e.g. > 2.4 often signals ASR loops).
    """
    raw = text.encode("utf-8")
    if not raw:
        return 0.0
    compressed = zlib.compress(raw, level=6)
    return round(len(raw) / max(len(compressed), 1), 4)


def distinct_n(tokens: List[str], n: int) -> float:
    """Ratio of unique n-grams to total n-grams (0.0 to 1.0)."""
    if len(tokens) < n:
        return 1.0 if tokens else 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return round(len(set(ngrams)) / len(ngrams), 4)


def detect_hallucinations(text: str) -> List[str]:
    """Return matched French ASR hallucination boilerplate snippets."""
    matches: List[str] = []
    for pattern in FR_HALLUCINATION_PATTERNS:
        for m in pattern.finditer(text):
            matches.append(m.group(0))
    return matches


def detect_contiguous_repeats(text: str) -> List[str]:
    """Return 2-8 word phrases occurring 3+ times in a row.

    The phrase must contain at least two distinct words: a single-word stutter
    ("gros gros gros gros") is spoken emphasis or hesitation, not an ASR loop.
    """
    return [
        m.group(1)
        for m in _RE_CONTIGUOUS_REPEAT.finditer(text)
        if len({w.lower() for w in m.group(1).split()}) >= 2
    ]


@dataclass
class HeuristicMetrics:
    num_chars: int
    num_bytes: int
    num_words: int
    compression_ratio: float
    distinct_2: float
    distinct_3: float
    hallucination_flag: bool
    hallucination_count: int
    repeat_loop_flag: bool = False
    repeat_loop_count: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def compute_heuristics(text: str) -> HeuristicMetrics:
    """Compute Tier 1 structural and anti-hallucination metrics."""
    words = [w.lower() for w in _RE_WORDS.findall(text)]
    hallucinations = detect_hallucinations(text)
    repeats = detect_contiguous_repeats(text)
    return HeuristicMetrics(
        num_chars=len(text),
        num_bytes=len(text.encode("utf-8")),
        num_words=len(words),
        compression_ratio=compression_ratio(text),
        distinct_2=distinct_n(words, 2),
        distinct_3=distinct_n(words, 3),
        hallucination_flag=len(hallucinations) > 0,
        hallucination_count=len(hallucinations),
        repeat_loop_flag=len(repeats) > 0,
        repeat_loop_count=len(repeats),
    )
