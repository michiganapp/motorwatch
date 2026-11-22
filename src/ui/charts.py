"""Plotly chart helpers with the MotorWatch dark theme."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

TEXT = "#d6eaff"
MUTED = "#9fb0c8"
GRID = "rgba(43, 61, 88, 0.65)"


def _base_layout(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 8, "r": 8, "t": 38, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": TEXT, "size": 12},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.12, "x": 0, "font": {"color": MUTED}},
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, color=MUTED)
    return fig


def trend_chart(history: pd.DataFrame, motor_id: str) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=history["time"],
            y=history["temperature_c"],
            name="Temperature °C",
            mode="lines",
            line={"color": "#58c4ef", "width": 2.5},
            fill="tozeroy",
            fillcolor="rgba(88, 196, 239, 0.08)",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=history["time"],
            y=history["risk"],
            name="Risk / 100",
            mode="lines",
            line={"color": "#ffbb64", "width": 2.5},
        ),
        secondary_y=True,
    )
    fig.add_hline(
        y=75,
        line_dash="dot",
        line_color="rgba(255, 131, 151, 0.7)",
        secondary_y=True,
    )
    fig.add_hline(
        y=40,
        line_dash="dot",
        line_color="rgba(255, 207, 98, 0.6)",
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Temperature °C", secondary_y=False)
    fig.update_yaxes(title_text="Risk / 100", range=[0, 100], secondary_y=True)
    fig.update_layout(title={"text": f"{motor_id} · last {len(history)} readings", "font": {"size": 13}})
    return _base_layout(fig, height=340)


def variable_chart(history: pd.DataFrame, variable: str, label: str, motor_id: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history["time"],
            y=history[variable],
            mode="lines",
            name=label,
            line={"color": "#5ad8ff", "width": 2.5},
            fill="tozeroy",
            fillcolor="rgba(90, 216, 255, 0.08)",
        )
    )
    fig.update_layout(
        title={"text": f"{motor_id} · {label} · last {len(history)} readings", "font": {"size": 13}}
    )
    return _base_layout(fig, height=320)


def risk_gauge(risk: int, status: str) -> go.Figure:
    color = {"healthy": "#4fe0a6", "warning": "#ffcf62", "critical": "#ff8397"}.get(
        status, "#3b82f6"
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk,
            number={"font": {"color": TEXT, "size": 26}, "suffix": "/100"},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": MUTED, "tickfont": {"color": MUTED}},
                "bar": {"color": color, "thickness": 0.28},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 40], "color": "rgba(79, 224, 166, 0.12)"},
                    {"range": [40, 75], "color": "rgba(255, 207, 98, 0.12)"},
                    {"range": [75, 100], "color": "rgba(255, 131, 151, 0.12)"},
                ],
            },
        )
    )
    fig.update_layout(
        height=210,
        margin={"l": 18, "r": 18, "t": 8, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": TEXT},
    )
    return fig
