from __future__ import annotations

import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_app_renders(monkeypatch) -> None:
    monkeypatch.setenv("PRINTSIGHT_CONFIG", str(ROOT / "configs" / "base.yaml"))
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=30)
    app.run()
    assert not app.exception
    assert len(app.title) == 1
    assert "PrintSight" in app.title[0].value
    os.environ.pop("PRINTSIGHT_CONFIG", None)


def test_streamlit_app_switches_to_camera_input(monkeypatch) -> None:
    monkeypatch.setenv("PRINTSIGHT_CONFIG", str(ROOT / "configs" / "base.yaml"))
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=30)
    app.run()
    assert not app.exception
    assert len(app.radio) == 1
    assert len(app.get("camera_input")) == 0

    app.radio[0].set_value("camera").run()
    assert not app.exception
    assert len(app.get("camera_input")) == 1
    os.environ.pop("PRINTSIGHT_CONFIG", None)
