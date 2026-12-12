"""Self-contained HTML visualization for token-level surprisal and broadcast timelines."""

from __future__ import annotations

import html
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .assessment import Assessment
from .heuristics import _RE_CONTIGUOUS_REPEAT, FR_HALLUCINATION_PATTERNS
from .scorer import TokenScore, WindowScore


def _nll_bg_color(nll: float) -> str:
    """Map token NLL to a soft heatmap background color."""
    if nll < 2.5:
        return "transparent"
    if nll < 5.5:
        # Amber gradient: 2.5 -> 5.5
        alpha = round(0.15 + 0.35 * ((nll - 2.5) / 3.0), 3)
        return f"rgba(245, 158, 11, {alpha})"
    # Red gradient: 5.5 -> 10.0+
    alpha = round(min(0.82, 0.35 + 0.47 * ((nll - 5.5) / 4.5)), 3)
    return f"rgba(239, 68, 68, {alpha})"


def _find_flagged_char_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for m in _RE_CONTIGUOUS_REPEAT.finditer(text):
        spans.append((m.start(), m.end(), "repetition_loop"))
    for pat in FR_HALLUCINATION_PATTERNS:
        for m in pat.finditer(text):
            spans.append((m.start(), m.end(), "asr_boilerplate"))
    return spans


def _render_timeline_svg(
    windows: Sequence[WindowScore], threshold: float = 1.50
) -> str:
    if len(windows) < 2:
        return ""
    width, height = 760, 120
    pad_l, pad_r, pad_t, pad_b = 42, 16, 12, 24
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    max_bpb = max(max(w.bpb for w in windows) + 0.25, threshold + 0.45, 2.0)
    min_bpb = 0.0

    def x_pos(i: int) -> float:
        return pad_l + (i / max(len(windows) - 1, 1)) * plot_w

    def y_pos(val: float) -> float:
        return pad_t + plot_h - ((val - min_bpb) / (max_bpb - min_bpb)) * plot_h

    pts = " ".join(f"{x_pos(i):.1f},{y_pos(w.bpb):.1f}" for i, w in enumerate(windows))
    thresh_y = y_pos(threshold)

    circles = []
    for i, w in enumerate(windows):
        color = "#dc2626" if w.bpb > threshold else "#2563eb"
        circles.append(
            f'<circle cx="{x_pos(i):.1f}" cy="{y_pos(w.bpb):.1f}" r="3.2" fill="{color}">'
            f"<title>Window {w.window_idx} ({w.num_tokens} tokens): BPB={w.bpb:.3f}, PPL={w.ppl:.1f}</title></circle>"
        )

    return f"""
    <div class="timeline">
      <div class="section-label">Broadcast Timeline (Window BPB, red &gt; {threshold:.2f})</div>
      <svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img" aria-label="Window BPB timeline">
        <line x1="{pad_l}" y1="{thresh_y:.1f}" x2="{width - pad_r}" y2="{thresh_y:.1f}"
              stroke="#dc2626" stroke-dasharray="4 4" stroke-width="1.2" opacity="0.7" />
        <text x="{pad_l - 6}" y="{thresh_y + 4:.1f}" text-anchor="end" font-size="10" fill="#dc2626">{threshold:.1f}</text>
        <text x="{pad_l - 6}" y="{pad_t + 8}" text-anchor="end" font-size="10" fill="#64748b">{max_bpb:.1f}</text>
        <text x="{pad_l - 6}" y="{pad_t + plot_h}" text-anchor="end" font-size="10" fill="#64748b">0.0</text>
        <polyline fill="none" stroke="#2563eb" stroke-width="1.8" points="{pts}" />
        {"".join(circles)}
      </svg>
    </div>
    """


def _render_token_heatmap(tokens: Sequence[TokenScore], smooth_window: int = 3) -> str:
    joined = "".join(t.text for t in tokens)
    flagged_spans = _find_flagged_char_spans(joined)

    # Centered rolling average NLL (default 3 tokens) to suppress isolated content-word spikes
    n = len(tokens)
    half = smooth_window // 2
    smoothed_nlls: list[float] = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        vals = [tokens[j].nll for j in range(lo, hi)]
        smoothed_nlls.append(sum(vals) / len(vals))

    parts: list[str] = []
    cursor = 0
    for tok, smooth_nll in zip(tokens, smoothed_nlls):
        start = cursor
        end = cursor + len(tok.text)
        cursor = end

        flag_kind = None
        for s, e, kind in flagged_spans:
            if start < e and end > s:
                flag_kind = kind
                break

        prob = math.exp(-tok.nll)
        bg = _nll_bg_color(smooth_nll)
        cls = "tok flag-loop" if flag_kind else "tok"
        title = f"NLL={tok.nll:.2f} (3-tok avg={smooth_nll:.2f}) | P={prob:.4f}"
        if flag_kind:
            title += f" | {flag_kind}"
        escaped = html.escape(tok.text)
        parts.append(
            f'<span class="{cls}" style="background:{bg}" title="{title}">{escaped}</span>'
        )

    return "".join(parts)


# Impresso web app page of an audio (radio) content item.
IMPRESSO_AUDIO_APP_URL = (
    "https://dev.impresso-project.ch/app/audio-content-item/{ci_id}"
)


def impresso_app_url(ci_id: str, medium: str = "radio") -> str | None:
    """Return the Impresso web app URL for a content item, or None if unknown."""
    if medium == "radio":
        return IMPRESSO_AUDIO_APP_URL.format(ci_id=ci_id)
    return None


def report_item(ci_id: str, result: Assessment, medium: str = "radio") -> dict:
    """Keep token and window objects for rendering without serializing them to JSON."""
    item = {"ci_id": ci_id, "medium": medium}
    if result.skip_reason:
        return {**item, "qa_score": None, "skip_reason": result.skip_reason}
    lm = result.lm
    assert lm is not None and result.qa is not None
    return {
        **item,
        **result.qa.to_dict(),
        "bpb": lm.bpb,
        "ppl": lm.ppl,
        "bpb_max_window": lm.bpb_max_window,
        "windows": lm.windows,
        "tokens": lm.tokens,
    }


def render_html_report(
    items: Sequence[dict[str, Any]], output_path: str | Path
) -> Path:
    """Render a standalone HTML report with timeline sparklines and token surprisal heatmaps."""
    cards: list[str] = []
    for item in items:
        ci_id = html.escape(str(item.get("ci_id", "unknown")))
        qa_score = item.get("qa_score", 0.0)
        qa_band = str(item.get("qa_band", "unknown"))
        qa_flags = item.get("qa_flags") or []
        bpb = item.get("bpb", 0.0)
        ppl = item.get("ppl", 0.0)
        bpb_max = item.get("bpb_max_window", bpb)
        windows: list[WindowScore] = item.get("windows") or []
        tokens: list[TokenScore] = item.get("tokens") or []
        app_url = item.get("app_url") or impresso_app_url(
            str(item.get("ci_id", "")), str(item.get("medium", "radio"))
        )
        title_html = (
            f'<a href="{html.escape(app_url)}" target="_blank" rel="noopener">{ci_id}</a>'
            if app_url
            else ci_id
        )

        if qa_score is None:
            reason = html.escape(str(item.get("skip_reason", "unknown")))
            cards.append(
                f'<section class="card"><h2>{title_html}</h2><p>Skipped ({reason})</p></section>'
            )
            continue

        max_label = "n/a" if bpb_max is None else f"{bpb_max:.3f}"
        if windows:
            worst = max(windows, key=lambda w: w.bpb)
            max_label += f" ({worst.num_tokens} tokens)"
        flags_html = "".join(
            f'<span class="flag-badge">{html.escape(f)}</span>' for f in qa_flags
        )
        timeline_html = _render_timeline_svg(windows)
        heatmap_html = _render_token_heatmap(tokens)

        cards.append(
            f"""
            <section class="card">
              <div class="card-header">
                <h2>{title_html}</h2>
                <div class="metrics">
                  <span class="pill band-{html.escape(qa_band)}">QA {qa_score:.3f} ({html.escape(qa_band)})</span>
                  <span class="metric">BPB <b>{bpb:.3f}</b></span>
                  <span class="metric">Max win <b>{max_label}</b></span>
                  <span class="metric">PPL <b>{ppl:.1f}</b></span>
                  {flags_html}
                </div>
              </div>
              {timeline_html}
              <div class="section-label">Token Surprisal Heatmap (hover tokens for NLL / P)</div>
              <div class="heatmap">{heatmap_html}</div>
            </section>
            """
        )

    doc_html = f"""<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>impresso-textqa-lm — QA Visualization</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 24px; }}
    .container {{ max-width: 960px; margin: 0 auto; }}
    h1 {{ font-size: 1.4rem; margin: 0 0 8px; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 0.85rem; margin-bottom: 20px; color: #334155; }}
    .swatch {{ display: inline-block; width: 12px; height: 12px; border-radius: 2px; vertical-align: -2px; margin-right: 4px; border: 1px solid #cbd5e1; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px 20px; margin-bottom: 20px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}
    .card-header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 12px; }}
    .card-header h2 {{ font-size: 1.05rem; margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
    .metrics {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: 0.85rem; }}
    .pill {{ padding: 3px 9px; border-radius: 999px; font-weight: 600; }}
    .band-high {{ background: #dcfce7; color: #166534; }}
    .band-medium {{ background: #fef3c7; color: #92400e; }}
    .band-low {{ background: #fee2e2; color: #991b1b; }}
    .flag-badge {{ background: #f3e8ff; color: #6b21a8; padding: 3px 8px; border-radius: 999px; font-weight: 600; font-size: 0.78rem; }}
    .section-label {{ font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: #64748b; margin: 12px 0 6px; }}
    .heatmap {{ line-height: 1.75; font-size: 0.96rem; white-space: pre-wrap; word-wrap: break-word; }}
    .tok {{ border-radius: 3px; padding: 1px 0; }}
    .flag-loop {{ border-bottom: 2.5px solid #9333ea; box-shadow: inset 0 -2px 0 rgba(147, 51, 234, 0.18); }}
  </style>
</head>
<body>
  <div class="container">
    <h1>impresso-textqa-lm — Problematic Zone Visualization</h1>
    <div class="legend">
      <span><span class="swatch" style="background:transparent"></span>Fluent (3-tok NLL &lt; 2.5)</span>
      <span><span class="swatch" style="background:rgba(245,158,11,0.35)"></span>Moderate (2.5–5.5)</span>
      <span><span class="swatch" style="background:rgba(239,68,68,0.55)"></span>High surprisal / likely error (&gt; 5.5)</span>
      <span><span class="swatch" style="background:#f3e8ff;border-color:#9333ea"></span>Purple underline = Repetition loop / boilerplate</span>
    </div>
    {"".join(cards)}
  </div>
</body>
</html>
"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc_html, encoding="utf-8")
    return out
