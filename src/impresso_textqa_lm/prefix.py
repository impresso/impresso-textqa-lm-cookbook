"""Unscored LM conditioning prefixes, configurable by medium and language.

The prefix is left context only: it is never scored. It removes cold-start bias on
the opening tokens of short content items. Media without metadata (e.g. handwritten
newspapers today) use `medium="none"`, which gives an empty prefix.
"""

from __future__ import annotations

from typing import Optional

# medium -> language -> template; {meta} is " (SOURCE, YEAR)" or "".
PREFIX_TEMPLATES: dict[str, dict[str, str]] = {
    "radio": {
        "fr": "Transcription d'une émission de radio francophone{meta} :\n",
        "de": "Transkription einer deutschsprachigen Radiosendung{meta}:\n",
        "en": "Transcript of a radio broadcast{meta}:\n",
    },
    "print": {
        "fr": "Article d'un journal historique{meta} :\n",
        "de": "Artikel aus einer historischen Zeitung{meta}:\n",
        "en": "Article from a historical newspaper{meta}:\n",
    },
    "handwritten": {
        "fr": "Transcription d'un journal manuscrit{meta} :\n",
        "de": "Transkription einer handschriftlichen Zeitung{meta}:\n",
        "en": "Transcription of a handwritten newspaper{meta}:\n",
    },
}

MEDIA = ("radio", "print", "handwritten", "none")


def build_prefix(
    medium: str = "radio",
    lg: Optional[str] = "fr",
    source: Optional[str] = None,
    year: Optional[int] = None,
) -> str:
    """Return the conditioning prefix ("" for medium 'none' or unknown language)."""
    if medium == "none":
        return ""
    if medium not in PREFIX_TEMPLATES:
        raise ValueError(f"unknown medium {medium!r}; expected one of {MEDIA}")
    template = PREFIX_TEMPLATES[medium].get(lg or "")
    if template is None:
        return ""
    parts = [p for p in (source, str(year) if year else None) if p]
    meta = f" ({', '.join(parts)})" if parts else ""
    return template.format(meta=meta)
