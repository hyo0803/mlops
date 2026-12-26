import numpy as np
import pandas as pd
import pytest

from estate.ml import train as tr


def test_house_split_does_not_depend_on_other_data():
    houses = pd.Series([f"55.{i}_37.{i}_9" for i in range(2000)])
    first = tr.in_test_houses(houses, 0.2)
    more = pd.concat([pd.Series([f"new{i}" for i in range(500)]), houses], ignore_index=True)
    assert (tr.in_test_houses(more, 0.2)[500:] == first).all()
    assert 0.15 < first.mean() < 0.25


def test_sample_keeps_all_fresh_rows():
    df = pd.DataFrame({"a": range(1000)})
    fresh = np.arange(1000) >= 950
    idx = tr.sample_rows(df, fresh, 100, 42)
    assert len(idx) == 100
    assert set(range(950, 1000)) <= set(idx)
    assert len(tr.sample_rows(df, fresh, None, 42)) == 1000


def test_segments_show_bias():
    X = pd.DataFrame({"rooms": [1, 1, 3], "area": [35, 38, 120], "object_type": [1, 1, 11]})
    seg = tr.segment_metrics(X, [10e6, 10e6, 100e6], [10e6, 10e6, 40e6])
    assert seg["rooms=1"]["mape"] == 0
    assert seg["area=>100"]["median_ratio"] == pytest.approx(0.4)


def listings(n_old, n_fresh):
    rng = np.random.default_rng(0)
    n = n_old + n_fresh
    area = rng.uniform(30, 100, n)
    old = pd.date_range("2021-01-01", periods=60).strftime("%Y-%m-%d").to_numpy()
    price = area * np.where(np.arange(n) < n_old, 200_000, 400_000)
    return pd.DataFrame({
        "date": np.where(np.arange(n) < n_old, old[np.arange(n) % 60], "2026-12-20"),
        "geo_lat": rng.uniform(55.6, 55.9, n), "geo_lon": rng.uniform(37.4, 37.8, n),
        "building_type": 1, "object_type": 1, "level": 3, "levels": 9, "rooms": 2,
        "area": area, "kitchen_area": 9.0, "price": price,
    })


@pytest.mark.parametrize("n_fresh, gate_on", [(300, "fresh"), (20, "test")])
def test_gate_uses_fresh_rows_when_enough(tmp_path, monkeypatch, n_fresh, gate_on):
    listings(600, n_fresh).to_csv(tmp_path / "l.csv", index=False)
    monkeypatch.setattr(tr, "MODEL_PATH", tmp_path / "m.joblib")
    monkeypatch.setattr(tr, "METRICS_PATH", tmp_path / "m.json")
    seen = {}

    def fake_log(pipe, params, result, metadata, X, y, gate):
        seen.update(gate=gate, dates=set(X["date"]))
        return {}

    monkeypatch.setattr(tr, "log_to_mlflow", fake_log)
    result = tr.train({"data": str(tmp_path / "l.csv"), "max_rows": None, "test_size": 0.2, "n_folds": 2,
                       "fresh_days": 14, "min_fresh_rows": 30, "random_state": 0,
                       "rf": {"n_estimators": 5, "max_depth": 6}})
    assert seen["gate"] == gate_on
    assert ("2026-12-20" in seen["dates"]) == (gate_on == "fresh")
    assert result["fresh"]["median_ratio"] < 0.7  # рост цен виден, хотя на старом holdout всё хорошо
