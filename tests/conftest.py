"""Keep reference artifacts created by local tests outside the experiment tree."""

import pytest


@pytest.fixture(autouse=True)
def isolate_reference_snapshots(monkeypatch, tmp_path):
    from cef import reference_jobs

    monkeypatch.setattr(reference_jobs, "REFERENCE_SNAPSHOT_DIR", tmp_path / "reference_snapshots")
