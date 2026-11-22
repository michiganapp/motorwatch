"""Small HTML/CSS render helpers for the MotorWatch dashboard.

Streamlit owns the layout; these helpers render the design-system pieces
(header, cards, pills, tables) as HTML so the app can match the visual language
of the original MotorWatch prototype.

Markdown treats lines indented by four spaces as code blocks, so every block is
compacted to a single line before it reaches ``st.markdown``.
"""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"


def compact(markup: str) -> str:
    """Flatten an indented HTML template so Markdown cannot read it as code."""

    return " ".join(line.strip() for line in markup.strip().splitlines())


def html_block(markup: str) -> None:
    st.markdown(compact(markup), unsafe_allow_html=True)


def inject_css() -> None:
    css = (ASSETS_DIR / "styles.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def header(role: str = "Reviewer") -> None:
    now = datetime.now().strftime("%d %b %Y · %H:%M")
    html_block(
        f"""
        <div class="mw-header">
          <div class="mw-brand">
            <div class="mw-logo">⚙</div>
            <div>
              <h1>Motor<span>Watch</span></h1>
              <p>Factory Intelligence · Predictive Maintenance · Ten-Motor Assembly Line</p>
            </div>
          </div>
          <div class="mw-header-right">
            <span class="mw-tag live">● SIMULATED DEMO</span>
            <span class="mw-tag">{html.escape(role)}</span>
            <span class="mw-tag">{now}</span>
          </div>
        </div>
        """
    )


def section(title: str, subtitle: str = "") -> None:
    html_block(
        f"""
        <div class="mw-section">
          <h2>{html.escape(title)}</h2>
          <span>{html.escape(subtitle)}</span>
        </div>
        """
    )


def pill(status: str) -> str:
    status = status.lower()
    return f'<span class="mw-pill {status}">{status.upper()}</span>'


def banner(critical: int, warning: int, healthy: int, tick: int) -> None:
    if critical:
        tone = "critical"
        title = "🚨 CRITICAL — manager attention required"
        text = f"{critical} critical motor(s). Investigate immediately. Simulation reading {tick}."
    elif warning:
        tone = ""
        title = "⚠ WARNING — review motor conditions"
        text = f"{warning} warning motor(s). Review sensor trends. Simulation reading {tick}."
    else:
        tone = "healthy"
        title = "✓ Fleet operating normally"
        text = f"No active warning or critical motors. Simulation reading {tick}."

    html_block(
        f"""
        <div class="mw-banner {tone}">
          <div>
            <h3>{title}</h3>
            <p>{text} · {healthy} healthy</p>
          </div>
          <div class="mw-tag">Demo thresholds: healthy &lt; 40 · warning 40–74 · critical 75+</div>
        </div>
        """
    )


def metric_cards(items: list[dict[str, Any]]) -> None:
    cards = []
    for item in items:
        tone = item.get("tone", "")
        cards.append(
            f'<div class="mw-metric {tone}">'
            f"<small>{html.escape(str(item['label']))}</small>"
            f"<strong>{html.escape(str(item['value']))}</strong>"
            f"<span>{html.escape(str(item.get('hint', '')))}</span>"
            "</div>"
        )
    st.markdown(f'<div class="mw-metrics">{"".join(cards)}</div>', unsafe_allow_html=True)


def motor_grid(motors: list[dict[str, Any]], selected: str | None = None) -> None:
    cards = []
    for motor in motors:
        status = motor["status"]
        selected_class = " selected" if motor["id"] == selected else ""
        cards.append(
            f'<a class="mw-card {status}{selected_class}" href="?motor={motor["id"]}" target="_self">'
            f'<div class="mw-card-head"><h3>{motor["id"]}</h3>{pill(status)}</div>'
            f'<div class="mw-risk">{motor["risk"]}<span> / 100 risk</span></div>'
            f'<div class="mw-sensor">🌡️ {motor["temp"]:.1f} °C</div>'
            f'<div class="mw-sensor">↻ {motor["rpm"]:,} RPM</div>'
            f'<div class="mw-sensor">Torque {motor["torque"]:.1f} Nm · wear {motor["wear"]:.0f} min</div>'
            '<div class="mw-card-foot">View history →</div>'
            "</a>"
        )
    st.markdown(f'<div class="mw-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def panel(content: str, class_name: str = "mw-panel") -> None:
    html_block(f'<div class="{class_name}">{content}</div>')


def kv_grid(items: list[tuple[str, str]]) -> str:
    cells = "".join(
        f"<div><small>{html.escape(label)}</small><strong>{html.escape(value)}</strong></div>"
        for label, value in items
    )
    return f'<div class="mw-kv">{cells}</div>'


def table(headers: list[str], rows: list[list[str]], empty: str = "No rows.") -> str:
    if not rows:
        return f'<p class="mw-note">{html.escape(empty)}</p>'
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f'<table class="mw-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def timeline(events: dict[str, int | None], tick: int) -> str:
    """Render simulated threshold events as a compact timeline."""

    def event_card(label: str, value: int | None, kind: str, note: str) -> str:
        reached = value is not None
        shown = f"Reading {value}" if reached else "Not reached"
        return (
            f'<div class="mw-event {kind if reached else ""}">'
            f"<small>{label}</small><strong>{shown}</strong><span>{note}</span>"
            "</div>"
        )

    warning = events.get("warning")
    failure = events.get("failure")
    if warning is not None and failure is not None and failure >= warning:
        lead = (failure - warning) * 5
        lead_text = f"{lead} simulated minutes"
    else:
        lead_text = "Not established"

    cards = [
        event_card("Warning threshold", warning, "warning", "risk ≥ 40"),
        event_card("Critical threshold", events.get("critical"), "critical", "risk ≥ 75"),
        event_card("Simulated failure", failure, "critical", "risk ≥ 95"),
        (
            '<div class="mw-event"><small>Warning → failure interval</small>'
            f"<strong>{lead_text}</strong>"
            "<span>simulation only · not validated prediction</span></div>"
        ),
    ]
    return f'<div class="mw-timeline">{"".join(cards)}</div>'
