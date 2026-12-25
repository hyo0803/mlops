from estate import update as up


def test_waits_until_download_finished(tmp_path):
    f = tmp_path / "offers_2.xlsx.crdownload"
    f.write_text("x")
    calls = []

    def fake_sleep(_):
        calls.append(1)
        if len(calls) == 2:            # браузер докачал файл
            f.rename(tmp_path / "offers_2.xlsx")

    snap = up.wait_until_stable(tmp_path, quiet_sec=0, sleep=fake_sleep)
    assert list(snap) == ["offers_2.xlsx"]


def test_commit_message():
    msg = up.commit_message({"rows": 400}, {"model_version": 7, "promoted": 1})
    assert msg == "update data: cian 400 listings, model v7 champion"
    assert up.commit_message({"rows": 1}, {"model_version": 8, "promoted": 0}).endswith("challenger")


def test_no_new_data_stops_early(monkeypatch):
    calls = []
    monkeypatch.setattr(up, "check_mlflow", lambda uri: None)
    monkeypatch.setattr(up, "dvc", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(up, "pipeline_changed", lambda: False)
    assert up.update(wait=False) is None
    assert calls == [("add", "data/raw/cian")]


def test_promoted_model_triggers_reload(monkeypatch):
    reloaded, committed = [], []
    monkeypatch.setattr(up, "check_mlflow", lambda uri: None)
    monkeypatch.setattr(up, "dvc", lambda *a, **k: None)
    monkeypatch.setattr(up, "pipeline_changed", lambda: True)
    monkeypatch.setattr(up, "read_json", lambda p: {"rows": 200} if "batch" in p else
                        {"gate": {"model_version": 5, "promoted": 1}, "test": {"mae": 2e6, "mape": 15}})
    monkeypatch.setattr(up, "reload_services", lambda urls, token: reloaded.append(urls))
    monkeypatch.setattr(up, "commit", lambda msg, push: committed.append(msg))
    msg = up.update(wait=False)
    assert reloaded and committed == [msg]
    assert "v5 champion" in msg


def test_run_uses_same_python(monkeypatch):
    import sys
    monkeypatch.setenv("PATH", "/usr/bin:/bin")  # venv не активирован
    assert up.run([sys.executable, "-c", "import os; print(os.environ['PATH'])"]).stdout.startswith(
        str(up.Path(sys.executable).parent))
