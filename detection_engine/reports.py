"""Detection report identifiers and export renderers."""

from __future__ import annotations

import html
import json
import random
import string
from datetime import datetime, timezone
from pathlib import Path


def new_report_id(prefix: str = "HAI-DX4K") -> str:
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    suffix = "".join(random.choices(string.ascii_uppercase + string.digits, k=4))
    return f"{prefix}-{date}-{suffix}"


def _bar(label: str, value: float, colour: str) -> str:
    return f"""
    <div class="bar-row">
      <span class="bar-label">{html.escape(label)}</span>
      <span class="bar-track"><span class="bar-fill" style="width:{value:.1f}%;background:{colour}"></span></span>
      <span class="bar-value">{value:.1f}%</span>
    </div>"""


def _flags_block(flags: list[dict]) -> str:
    if not flags:
        return "<p>No passage was strong enough to flag. The detector found no dominant AI-like signal.</p>"
    items = []
    for flag in flags:
        signals = flag.get("signals") or []
        signal_text = ", ".join(html.escape(str(name)) for name in signals) or "no single dominant signal"
        items.append(
            f"<li><blockquote>{html.escape(str(flag.get('quote', '')))}</blockquote>"
            f"<p class='flag-meta'><span class=\"sentence {html.escape(str(flag.get('label', 'mixed')))}\">"
            f"{html.escape(str(flag.get('label', 'mixed')).upper())}</span> "
            f"score {float(flag.get('score', 0)):.0f} &middot; signal: {signal_text}</p></li>"
        )
    return f"<ul class='flags'>{''.join(items)}</ul>"


def _projection_block(projection: dict | None) -> str:
    if not projection or not projection.get("detectors"):
        return "<p>No projected detector panel available for this report.</p>"
    rows = "".join(
        f"<tr><td>{html.escape(str(item['label']))}</td><td>{html.escape(str(item['family']))}</td>"
        f"<td><strong>{float(item['projected']):.0f}%</strong></td>"
        f"<td>{float(item['low']):.0f}&ndash;{float(item['high']):.0f}%</td>"
        f"<td>{float(item['delta']):+.0f}</td></tr>"
        for item in projection["detectors"]
    )
    return f"""<table>
<tr><th>Detector</th><th>Signal family it weights</th><th>Projected</th><th>Band</th><th>vs local</th></tr>
{rows}</table>
<p class="note">{html.escape(str(projection.get('note', '')))}</p>"""


def _challenge_block(points: list[dict]) -> str:
    if not points:
        return "<p>No challengeable signals for this text.</p>"
    rows = []
    for point in points:
        reference = point.get("reference")
        if reference:
            comparison = (
                f"you {reference['observed']} {html.escape(str(reference['unit']))} &middot; "
                f"human {reference['human']} &middot; AI {reference['ai']} "
                f"&rarr; nearer <strong>{html.escape(str(reference['nearer']).upper())}</strong>"
            )
        else:
            comparison = "no published human/AI mean for this signal"
        rows.append(
            f"<tr><td>{html.escape(str(point['label']))}</td>"
            f"<td>{float(point['value']):.2f} <em>({html.escape(str(point['direction']))})</em></td>"
            f"<td>{comparison}</td></tr>"
        )
    return f"""<table>
<tr><th>Signal</th><th>This text</th><th>Comparison</th></tr>
{''.join(rows)}</table>"""


def _benchmark_block(benchmark: dict | None) -> str:
    if not benchmark:
        return (
            "<p class='note'>No measured benchmark on file yet. Run "
            "<code>training/scripts/evaluate_detector.py</code> to record accuracy "
            "and false-positive rates; until then this report quotes no accuracy figure.</p>"
        )
    fp = benchmark.get("false_positive_rate")
    fp_text = f"{fp * 100:.1f}%" if isinstance(fp, (int, float)) else "n/a"
    sample = benchmark.get("samples") or benchmark.get("size") or benchmark.get("n")
    sample_text = f" &middot; {sample} samples" if sample else ""
    return (
        f"<p class='metrics'><span class='metric'><strong>{benchmark.get('accuracy_percent', 0):.1f}%</strong> "
        f"accuracy</span><span class='metric'><strong>{fp_text}</strong> false positives</span>"
        f"<span class='src'>Measured &middot; {html.escape(str(benchmark.get('dataset', 'internal test')))}{sample_text}</span></p>"
    )


def render_html(report: dict) -> str:
    """Render a standalone, printable detection report."""
    score = report["score"]
    colour = "#c0392b" if score >= 70 else "#b9770e" if score >= 45 else "#1e8449"
    bullets = "".join(
        f"<li><p>{html.escape(item['text'])}</p>"
        + (f"<blockquote>{html.escape(item['example'])}</blockquote>" if item.get("example") else "")
        + "</li>"
        for item in report.get("analysis", [])
    )
    sentence_html = "".join(
        f'<span class="sentence {item["label"]}" title="Score: {item["score"]}">'
        f'{html.escape(item["text"])}</span> '
        for item in report.get("sentences", [])
    )
    probabilities = report["probabilities"]
    metadata = report["metadata"]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>AI Detection Report — {html.escape(report['report_id'])}</title>
<style>
body{{font-family:Inter,Segoe UI,Arial,sans-serif;color:#1f2933;margin:0;background:#f4f6f8}}
.page{{max-width:900px;margin:0 auto;background:#fff;padding:48px 56px;box-shadow:0 2px 18px #0001}}
h1{{font-size:26px;letter-spacing:.04em;margin:0}} h2{{font-size:18px;margin-top:32px;border-bottom:2px solid #e5e7eb;padding-bottom:6px}}
.meta{{color:#64748b;font-size:13px;margin-top:8px}} .score{{font-size:64px;font-weight:700;color:{colour};margin:18px 0 0}}
.category{{font-size:22px;font-weight:600;color:{colour}}} .badge{{display:inline-block;padding:4px 12px;border-radius:999px;background:{colour}18;color:{colour};font-size:12px;font-weight:700;letter-spacing:.05em}}
.bar-row{{display:flex;align-items:center;gap:12px;margin:8px 0;font-size:14px}}.bar-label{{width:220px}}.bar-track{{flex:1;height:10px;background:#e5e7eb;border-radius:6px;overflow:hidden}}.bar-fill{{display:block;height:100%}}.bar-value{{width:64px;text-align:right}}
blockquote{{border-left:3px solid #cbd5e1;margin:8px 0 0;padding:6px 14px;color:#475569;font-style:italic}}
.sentence{{padding:2px 1px;border-radius:3px}}.sentence.ai{{background:#fee2e2}}.sentence.mixed{{background:#fef3c7}}.sentence.human{{background:#dcfce7}}
.legend span{{display:inline-block;padding:3px 10px;margin-right:8px;border-radius:4px;font-size:12px}}
table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border:1px solid #e5e7eb;padding:8px;text-align:left}}th{{background:#f8fafc}}
.metrics{{display:flex;flex-wrap:wrap;gap:20px;align-items:baseline;margin:14px 0 0}}
.metric{{font-size:14px;color:#475569}}.metric strong{{font-size:22px;color:#0F3C65}}
.src{{font-size:12px;color:#94a3b8}}
.note{{font-size:12px;color:#64748b;margin-top:8px}}
.flags{{list-style:none;padding:0;margin:0}}.flags li{{margin:0 0 14px}}
.flag-meta{{font-size:12px;color:#475569;margin:6px 0 0}}
.disclaimer{{margin-top:32px;padding:16px;background:#f8fafc;border:1px solid #e5e7eb;border-radius:8px;font-size:13px;color:#475569}}
</style></head><body><div class="page">
<h1>AI DETECTION REPORT</h1>
<div class="meta">{html.escape(report['created_at'])} · {html.escape(report['report_id'])}<br>
Powered by HumaniseAI local detector — no cloud service</div>
<div class="score">{score:.0f}%</div>
<div class="category">{html.escape(report['category'])}</div>
<p><span class="badge">{html.escape(report['uncertainty']['confidence'].upper())} CONFIDENCE</span></p>
{_benchmark_block(report.get('benchmark'))}
<h2>Score composition</h2>
{_bar('AI-generated', probabilities['ai_generated'], '#c0392b')}
{_bar('AI-assisted / paraphrased', probabilities['ai_assisted_or_paraphrased'], '#b9770e')}
{_bar('Likely human', probabilities['likely_human'], '#1e8449')}
<h2>Flagged passages</h2>
{_flags_block(report.get('flags', []))}
<h2>How other detectors would likely score this</h2>
{_projection_block(report.get('detector_projection'))}
<h2>Challenge a false positive</h2>
{_challenge_block(report.get('challenge', []))}
<h2>Analysis</h2><ul>{bullets}</ul>
<h2>Submission metadata</h2>
<table>
<tr><th>Word count</th><td>{metadata['word_count']}</td><th>Character count</th><td>{metadata['char_count']}</td></tr>
<tr><th>Sentence count</th><td>{metadata['sentence_count']}</td><th>Language</th><td>{html.escape(metadata['language'])}</td></tr>
<tr><th>Detector model</th><td>{html.escape(report['model']['name'])} {html.escape(report['model']['version'])}</td><th>Report ID</th><td>{html.escape(report['report_id'])}</td></tr>
</table>
<h2>Sentence-level analysis</h2>
<p class="legend"><span class="sentence ai">AI-like</span><span class="sentence mixed">Mixed</span><span class="sentence human">Human-like</span></p>
<p>{sentence_html or 'No sentence-level data.'}</p>
<div class="disclaimer">{html.escape(report['disclaimer'])} {html.escape(report['uncertainty']['note'])}</div>
</div></body></html>"""


def render_pdf(report: dict, destination: str | Path) -> Path:
    """Render a compact PDF report using reportlab (optional dependency)."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
        from reportlab.lib import colors
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("PDF export requires reportlab: pip install reportlab") from exc
    destination = Path(destination)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("AI DETECTION REPORT", styles["Title"]),
        Paragraph(f"{report['report_id']} — {report['created_at']}", styles["Normal"]),
        Spacer(1, 12),
        Paragraph(f"Score: {report['score']:.0f}% — {report['category']}", styles["Heading1"]),
        Spacer(1, 12),
    ]

    benchmark = report.get("benchmark")
    if benchmark:
        fp = benchmark.get("false_positive_rate")
        fp_text = f"{fp * 100:.1f}%" if isinstance(fp, (int, float)) else "n/a"
        story.append(
            Paragraph(
                f"Measured accuracy {benchmark.get('accuracy_percent', 0):.1f}% | "
                f"false positives {fp_text}",
                styles["Normal"],
            )
        )
        story.append(Spacer(1, 12))

    flags = report.get("flags", [])
    if flags:
        story.append(Paragraph("Flagged passages", styles["Heading2"]))
        for flag in flags:
            signals = ", ".join(str(name) for name in (flag.get("signals") or [])) or "no single dominant signal"
            story.append(Paragraph(f"“{html.escape(str(flag.get('quote', '')))}”", styles["Italic"]))
            story.append(
                Paragraph(
                    f"{html.escape(str(flag.get('label', 'mixed')).upper())} — score "
                    f"{float(flag.get('score', 0)):.0f} — signal: {html.escape(signals)}",
                    styles["Normal"],
                )
            )
            story.append(Spacer(1, 6))
        story.append(Spacer(1, 6))

    projection = report.get("detector_projection")
    if projection and projection.get("detectors"):
        story.append(Paragraph("How other detectors would likely score this", styles["Heading2"]))
        rows = [["Detector", "Signal family", "Projected", "vs local"]]
        for item in projection["detectors"]:
            rows.append(
                [
                    str(item["label"]),
                    str(item["family"]),
                    f"{float(item['projected']):.0f}%",
                    f"{float(item['delta']):+.0f}",
                ]
            )
        table = Table(rows, hAlign="LEFT")
        table.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e5e7eb")),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f8fafc")),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(table)
        story.append(Paragraph(html.escape(str(projection.get("note", ""))), styles["Normal"]))
        story.append(Spacer(1, 12))

    points = report.get("challenge", [])
    if points:
        story.append(Paragraph("Challenge a false positive", styles["Heading2"]))
        rows = [["Signal", "This text", "Human", "AI", "Nearer"]]
        for point in points:
            reference = point.get("reference")
            if reference:
                rows.append(
                    [
                        str(point["label"]),
                        str(reference["observed"]),
                        str(reference["human"]),
                        str(reference["ai"]),
                        str(reference["nearer"]).upper(),
                    ]
                )
            else:
                rows.append([str(point["label"]), f"{float(point['value']):.2f}", "-", "-", str(point["direction"])])
        table = Table(rows, hAlign="LEFT")
        table.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e5e7eb")),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f8fafc")),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(table)
        story.append(Spacer(1, 12))

    story.append(Paragraph("Analysis", styles["Heading2"]))
    for item in report.get("analysis", []):
        story.append(Paragraph(html.escape(item["text"]), styles["BodyText"]))
        if item.get("example"):
            story.append(Paragraph(f"“{html.escape(item['example'])}”", styles["Italic"]))
        story.append(Spacer(1, 8))
    story.append(Paragraph(html.escape(report["disclaimer"]), styles["Normal"]))
    SimpleDocTemplate(str(destination), pagesize=A4).build(story)
    return destination


def save_report(report: dict, directory: str | Path) -> dict[str, Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = report["report_id"]
    json_path = directory / f"{stem}.json"
    html_path = directory / f"{stem}.html"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    html_path.write_text(render_html(report), encoding="utf-8")
    return {"json": json_path, "html": html_path}