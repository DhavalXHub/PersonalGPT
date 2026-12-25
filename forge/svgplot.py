"""A small SVG line-and-point plot writer, for docs figures without a plotting library.

Axes can be logarithmic. Text uses the reader's system sans-serif font, so the file needs nothing
from the network.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from xml.sax.saxutils import escape


@dataclass
class Series:
    label: str
    xs: Sequence[float]
    ys: Sequence[float]
    points: bool = True
    line: bool = False
    dashed: bool = False
    color: str = "#1f2937"


@dataclass
class Plot:
    title: str
    x_label: str
    y_label: str
    x_log: bool = False
    y_log: bool = False
    width: int = 640
    height: int = 400
    series: list[Series] = field(default_factory=list[Series])
    notes: list[str] = field(default_factory=list[str])


def _ticks(lo: float, hi: float, log: bool) -> list[float]:
    if log:
        first, last = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
        ticks = [10.0**e * m for e in range(first, last + 1) for m in (1, 2, 5)]
        return [t for t in ticks if lo <= t <= hi] or [lo, hi]
    span = hi - lo or 1.0
    step = 10 ** math.floor(math.log10(span / 5))
    for mult in (1, 2, 5, 10):
        if span / (step * mult) <= 6:
            step *= mult
            break
    start = math.ceil(lo / step) * step
    count = int((hi - start) / step + 1e-9) + 1
    return [start + i * step for i in range(count)]


def _fmt(v: float) -> str:
    if v == 0:
        return "0"
    if abs(v) >= 1e6:
        return f"{v / 1e6:g}M"
    if abs(v) >= 1e3:
        return f"{v / 1e3:g}k"
    return f"{v:.3g}"


def render(plot: Plot) -> str:
    # One series is named by the title and axis; a legend would only repeat it. A legend for more sits
    # in a row of its own above the plot, where it can never cover a point.
    legend = plot.series if len(plot.series) > 1 else []
    left, right, top, bottom = 72, 20, 40 + (20 if legend else 0), 56 + 16 * len(plot.notes)
    w, h = plot.width - left - right, plot.height - top - bottom
    xs = [x for s in plot.series for x in s.xs]
    ys = [y for s in plot.series for y in s.ys]
    x_lo, x_hi, y_lo, y_hi = min(xs), max(xs), min(ys), max(ys)
    if plot.x_log:
        x_lo, x_hi = x_lo / 1.3, x_hi * 1.3
    if plot.y_log:
        y_lo, y_hi = y_lo / 1.05, y_hi * 1.05
    else:
        pad = (y_hi - y_lo) * 0.08 or 0.1
        y_lo, y_hi = y_lo - pad, y_hi + pad

    def tx(v: float) -> float:
        if plot.x_log:
            return left + w * (math.log(v) - math.log(x_lo)) / (math.log(x_hi) - math.log(x_lo))
        return left + w * (v - x_lo) / ((x_hi - x_lo) or 1)

    def ty(v: float) -> float:
        if plot.y_log:
            return top + h * (1 - (math.log(v) - math.log(y_lo)) / (math.log(y_hi) - math.log(y_lo)))
        return top + h * (1 - (v - y_lo) / ((y_hi - y_lo) or 1))

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {plot.width} {plot.height}" '
        f'width="{plot.width}" height="{plot.height}" font-family="system-ui, sans-serif" font-size="12">',
        f'<rect width="{plot.width}" height="{plot.height}" fill="#ffffff"/>',
        f'<text x="{left}" y="24" font-size="14" font-weight="600" fill="#111827">'
        f"{escape(plot.title)}</text>",
    ]
    for t in _ticks(x_lo, x_hi, plot.x_log):
        x = tx(t)
        out.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + h}" stroke="#e5e7eb"/>')
        label = f'<text x="{x:.1f}" y="{top + h + 16}" text-anchor="middle" fill="#374151">{_fmt(t)}</text>'
        out.append(label)
    for t in _ticks(y_lo, y_hi, plot.y_log):
        y = ty(t)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + w}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        out.append(f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" fill="#374151">{_fmt(t)}</text>')
    out.append(f'<rect x="{left}" y="{top}" width="{w}" height="{h}" fill="none" stroke="#9ca3af"/>')
    out.append(
        f'<text x="{left + w / 2}" y="{top + h + 36}" text-anchor="middle" fill="#111827">'
        f"{escape(plot.x_label)}</text>"
    )
    out.append(
        f'<text transform="translate(18 {top + h / 2}) rotate(-90)" text-anchor="middle" fill="#111827">'
        f"{escape(plot.y_label)}</text>"
    )
    for s in plot.series:
        pts = list(zip(s.xs, s.ys, strict=True))
        if s.line and len(pts) > 1:
            path = " ".join(f"{tx(x):.1f},{ty(y):.1f}" for x, y in pts)
            dash = ' stroke-dasharray="5 4"' if s.dashed else ""
            out.append(f'<polyline points="{path}" fill="none" stroke="{s.color}" stroke-width="1.5"{dash}/>')
        if s.points:
            out += [f'<circle cx="{tx(x):.1f}" cy="{ty(y):.1f}" r="3.5" fill="{s.color}"/>' for x, y in pts]
    out += _legend(legend, left, 48)
    for i, note in enumerate(plot.notes):
        out.append(f'<text x="{left}" y="{top + h + 56 + 16 * i}" fill="#374151">{escape(note)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def _legend(series: Sequence[Series], x: float, y: float) -> list[str]:
    out: list[str] = []
    for s in series:
        if s.points:
            out.append(f'<circle cx="{x + 8}" cy="{y - 4}" r="3.5" fill="{s.color}"/>')
        else:
            dash = ' stroke-dasharray="5 4"' if s.dashed else ""
            ends = f'x1="{x}" y1="{y - 4}" x2="{x + 16}" y2="{y - 4}"'
            out.append(f'<line {ends} stroke="{s.color}" stroke-width="1.5"{dash}/>')
        out.append(f'<text x="{x + 22}" y="{y}" fill="#111827">{escape(s.label)}</text>')
        x += 22 + 7 * len(s.label) + 20  # about 7 px a character at 12 px
    return out
