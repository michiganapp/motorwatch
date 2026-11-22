"""UI prototype tests: mock replay, thresholds and HTML helpers."""

from __future__ import annotations

import pandas as pd

from src.ui import mock_data as md
from src.ui.theme import compact, pill, table, timeline


def test_status_bands():
    assert md.status_for(2) == "healthy"
    assert md.status_for(39.9) == "healthy"
    assert md.status_for(40) == "warning"
    assert md.status_for(74.9) == "warning"
    assert md.status_for(75) == "critical"


def test_fleet_has_ten_motors():
    motors = md.build_motors("mixed", tick=0)
    assert len(motors) == 10
    assert [m["id"] for m in motors] == [f"M-{i + 1:02d}" for i in range(10)]
    assert all(0 <= m["risk"] <= 100 for m in motors)


def test_risk_clamps_and_injection_lifts_m03():
    normal = md.motor_at(2, "mixed", tick=12)["risk"]
    injected = md.motor_at(2, "mixed", tick=12, inject_tick=12)["risk"]
    assert injected >= 75
    assert injected > normal


def test_history_frame_columns_and_order():
    history = md.history_frame(0, "mixed", tick=20, window=10)
    assert isinstance(history, pd.DataFrame)
    assert list(history.columns) == [
        "tick",
        "time",
        "temperature_c",
        "rpm",
        "torque_nm",
        "tool_wear_min",
        "risk",
        "status",
    ]
    assert history["tick"].tolist() == list(range(11, 21))


def test_threshold_events_detect_first_crossings():
    history = md.history_frame(4, "mixed", tick=40, window=40)
    events = md.threshold_events(history)
    assert events["warning"] is not None
    assert events["critical"] is not None
    assert events["critical"] >= events["warning"]


def test_compact_removes_indentation():
    assert compact("\n    <div>\n      <p>x</p>\n    </div>\n") == "<div> <p>x</p> </div>"


def test_pill_and_table_render():
    assert pill("critical") == '<span class="mw-pill critical">CRITICAL</span>'
    rendered = table(["A"], [["<b>1</b>"]])
    assert "<table" in rendered and "<td><b>1</b></td>" in rendered
    assert "No rows" in table(["A"], [])


def test_timeline_marks_unreached_thresholds():
    rendered = timeline({"warning": 3, "critical": 8, "failure": None}, tick=8)
    assert "Reading 3" in rendered
    assert "Reading 8" in rendered
    assert "Not reached" in rendered
    assert "Not established" in rendered
