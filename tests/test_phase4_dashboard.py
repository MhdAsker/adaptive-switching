"""Dashboard tests use fixtures under pytest's temporary directories."""

import json
from pathlib import Path

import pandas as pd
import pytest

from dashboard.components.data import artifact, evidence, receipt


def test_artifact_loading_with_software_fixture(tmp_path):
    assert artifact(tmp_path, "summary").empty
    assert evidence(receipt(tmp_path)) == "Awaiting audited research artifacts"
    pd.DataFrame({"profit_eur": [12.0]}).to_parquet(tmp_path / "summary.parquet", index=False)
    (tmp_path / "run.json").write_text(json.dumps({"data_kind": "synthetic_test"}))
    assert evidence(receipt(tmp_path)) == "Illustrative software demonstration"
    assert artifact(tmp_path, "summary")["profit_eur"].tolist() == [12.0]
    with pytest.raises(ValueError):
        artifact(tmp_path, "../unknown")


def test_streamlit_empty_workspace(monkeypatch, tmp_path):
    harness = pytest.importorskip("streamlit.testing.v1")
    for key in ("MOE_TRADING_RUN", "MOE_ADAPTIVE_RUN", "MOE_EXPERT_RUN"):
        monkeypatch.setenv(key, str(tmp_path))
    app = harness.AppTest.from_file(str(Path("dashboard/app.py"))).run()
    assert not app.exception
    assert "No audited results" in app.info[0].value
    app.radio[0].set_value("Economics").run()
    assert not app.exception
