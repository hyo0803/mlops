import pandas as pd
import yaml

from estate.ml import train as tr


def test_first_model_becomes_champion():
    assert tr.should_promote({"mae": 2.0e6, "mape": 15.0}, None, 0.01)


def test_promote_requires_better_mae_and_not_worse_mape():
    champion = {"mae": 2.0e6, "mape": 15.0}
    assert tr.should_promote({"mae": 1.9e6, "mape": 14.9}, champion, 0.01)
    assert not tr.should_promote({"mae": 1.995e6, "mape": 14.0}, champion, 0.01)  # прирост < 1%
    assert not tr.should_promote({"mae": 1.5e6, "mape": 16.0}, champion, 0.01)    # MAPE хуже


def test_house_key_groups_flats_of_one_house():
    df = pd.DataFrame({
        "geo_lat": [55.751201, 55.751204, 55.80],
        "geo_lon": [37.617801, 37.617799, 37.60],
        "levels": [9, 9, 9],
    })
    key = tr.house_key(df)
    assert key[0] == key[1]
    assert key[0] != key[2]


def test_dvc_data_md5_reads_lock(tmp_path):
    lock = {"stages": {"build": {"outs": [{"path": "data/processed/listings.csv", "md5": "abc"}]}}}
    path = tmp_path / "dvc.lock"
    path.write_text(yaml.safe_dump(lock))
    assert tr.dvc_data_md5("data/processed/listings.csv", str(path)) == "abc"
    assert tr.dvc_data_md5("other.csv", str(path)) == "unknown"


def test_metrics_in_rubles():
    m = tr.metrics([10e6, 20e6], [11e6, 18e6])
    assert m["mae"] == 1.5e6
    assert round(m["mape"], 1) == 10.0


class _Champion:
    def predict(self, X):
        import numpy as np
        return np.log1p(np.full(len(X), 10e6))


def test_champion_is_evaluated_on_same_holdout():
    class MV:
        version = "3"

    class Client:
        def get_model_version_by_alias(self, name, alias):
            return MV()

    version, m = tr.evaluate_champion(Client(), pd.DataFrame({"a": [1, 2]}), [10e6, 20e6],
                                      load_model=lambda uri: _Champion())
    assert version == "3"
    assert round(m["mae"]) == 5_000_000


def test_broken_champion_is_replaced():
    class MV:
        version = "1"

    class Client:
        def get_model_version_by_alias(self, name, alias):
            return MV()

    def boom(uri):
        raise ValueError("features mismatch")

    version, m = tr.evaluate_champion(Client(), pd.DataFrame({"a": [1]}), [1e6], load_model=boom)
    assert (version, m) == ("1", None)
    assert tr.should_promote({"mae": 1.0, "mape": 1.0}, m, 0.01)
