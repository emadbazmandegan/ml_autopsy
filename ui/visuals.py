"""Accessible, deterministic SVG shared by the dashboard and the README."""

from html import escape

from engine.audit import OUTCOMES, Audit

COLORS = ("#62E6BA", "#FFAA7C", "#BAACFF", "#415472")
TEXT, MUTED = "#F7FAFF", "#ADBDD3"


def _text(x, y, value, size=16, color=TEXT, weight=400, align="start", tracking=0):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
        f'letter-spacing="{tracking}" text-anchor="{align}">{escape(str(value))}</text>'
    )


def _rect(x, y, w, h, color, r=4):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>'


def _left(result, paired):
    scored = any(m["uses_scores"] for m in result.models)
    caption = f"CUTOFF   {result.threshold:g}" if scored else "SUPPLIED LABELS"
    svg = [
        _text(
            36,
            44,
            f"{'MODEL COMPARISON' if paired else 'CLASSIFIER AUDIT'}    /    {caption}",
            13,
            COLORS[0],
            700,
            tracking=1.7,
        )
    ]
    if paired:
        fixed, new = result.counts["Fixed"], result.counts["Regressed"]
        headline = f"{fixed:,} fixed. {new:,} new {'error' if new == 1 else 'errors'}."
        a, b = (m["metrics"] for m in result.models)
        detail = (
            f"Accuracy {(b['accuracy'] - a['accuracy']) * 100:+.1f} pp"
            f"     /     Recall {(b['recall'] - a['recall']) * 100:+.1f} pp"
        )
    else:
        model = result.models[0]
        count = model["errors"]
        headline = f"{count:,} {'error' if count == 1 else 'errors'} in {len(result.rows):,} rows."
        cm = model["metrics"]["confusion_matrix"]
        detail = f"{cm['fp']:,} false positives    /    {cm['fn']:,} false negatives"
    svg.append(_text(34, 103, headline, min(44, 920 / len(headline)), weight=700, tracking=-1.4))
    svg.append(_text(36, 140, detail, 19, MUTED))
    xs = (335, 436, 530)
    svg.append(_text(36, 193, "MODEL", 12, MUTED, 700, tracking=1.5))
    for x, title in zip(xs, ("ACCURACY", "RECALL", "ERRORS")):
        svg.append(_text(x, 193, title, 12, MUTED, 700, "end", 1.2))
    for i, m in enumerate(result.models):
        y = 232 + 46 * i
        svg.append(_rect(36, y - 26, 494, 1, "#354765", 0))
        svg.append(_text(36, y + 4, m["name"], 18, TEXT, 600))
        metrics = m["metrics"]
        values = (f"{metrics['accuracy']:.1%}", f"{metrics['recall']:.1%}", f"{m['errors']:,}")
        for x, value in zip(xs, values):
            svg.append(_text(x, y + 4, value, 18, TEXT, 600, "end"))
    return "".join(svg), headline, detail


def _right(result, paired):
    labels = OUTCOMES if paired else ("True positive", "False positive", "False negative", "True negative")
    keys = labels if paired else ("TP", "FP", "FN", "TN")
    values = result.rows["Outcome" if paired else "A result"]
    counts = [int((values == key).sum()) for key in keys]
    total = len(values)
    tiles = total <= 190
    svg = [_text(28, 44, f"OUTCOMES    /    {total:,} ROWS", 13, MUTED, 700, tracking=1.6)]
    if tiles:
        # Preserve input order. Smaller datasets keep the same reading direction.
        cols = 19 if total <= 95 else 27
        spacing = 469 / cols
        size = spacing - 4
        for i, value in enumerate(values):
            x, y = 28 + i % cols * spacing, 66 + (i // cols) * spacing
            color = COLORS[keys.index(value)]
            svg.append(_rect(round(x, 2), round(y, 2), round(size, 2), round(size, 2), color))
            if paired and value in keys[:2]:
                svg.append(
                    _text(
                        round(x + size / 2, 2),
                        round(y + size * 0.75, 2),
                        "+" if value == keys[0] else "−",
                        int(size * 0.79),
                        "#101F35",
                        700,
                        "middle",
                    )
                )
        subtitle = "One square per row, in input order"
    else:
        start = 28
        for count, color in zip(counts, COLORS):
            width = count / total * 465
            svg.append(_rect(round(start, 2), 84, round(width, 2), 74, color, 0))
            start += width
        subtitle = "Share of all rows"
    svg.append(_text(28, 211, subtitle, 14, MUTED))
    for i, (label, count) in enumerate(zip(labels, counts)):
        x, y = 28 + i % 2 * 245, 247 + 35 * (i // 2)
        svg.append(_rect(x, y - 13, 14, 14, COLORS[i], 3))
        svg.append(_text(x + 24, y, label, 16, TEXT))
        svg.append(_text(x + 217, y, f"{count:,}", 18, TEXT, 700, "end"))
    return "".join(svg), ", ".join(f"{count} {label.lower()}" for label, count in zip(labels, counts))


def overview(result: Audit, narrow=False) -> str:
    paired = len(result.models) == 2
    left, title, detail = _left(result, paired)
    right, description = _right(result, paired)
    width, height, position = (565, 634, "8 310") if narrow else (1120, 320, "584 0")
    divider = _rect(34, 310, 486, 1, "#354765") if narrow else _rect(571, 32, 1, 252, "#354765")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">'
        f'<title id="title">{escape(title)}</title><desc id="desc">{escape(detail + ". " + description)}</desc>'
        '<defs><linearGradient id="night" x2="1" y2="1">'
        '<stop stop-color="#0C192D"/><stop offset="1" stop-color="#1A2D4B"/></linearGradient></defs>'
        + _rect(0, 0, width, height, "url(#night)", 20)
        + '<g font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif">'
        + left
        + divider
        + f'<g transform="translate({position})">'
        + right
        + "</g></g></svg>"
    )
