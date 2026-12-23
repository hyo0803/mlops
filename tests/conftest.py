import numpy as np
import pytest

from service.app import create_app
from service.model import ModelBundle
from service.storage import Storage

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}

REFERENCE = {
    "area": {"edges": [10, 30, 40, 50, 60, 80, 500], "share": [0.1, 0.2, 0.2, 0.2, 0.2, 0.1], "mean": 55.0},
}


class FixedPipeline:
    def predict(self, frame):
        return np.full(len(frame), np.log1p(15_000_000))


class BrokenPipeline:
    def predict(self, frame):
        raise RuntimeError("boom")


@pytest.fixture
def storage(tmp_path):
    return Storage(f"sqlite:///{tmp_path / 'logs.db'}")


def make_app(storage, pipeline):
    bundle = ModelBundle(pipeline=pipeline, metadata={"reference": REFERENCE}, version="test-v1")
    return create_app(config={"TESTING": True, "APP_TOKEN": TOKEN}, model_bundle=bundle, storage=storage)


@pytest.fixture
def client(storage):
    return make_app(storage, FixedPipeline()).test_client()


@pytest.fixture
def broken_client(storage):
    return make_app(storage, BrokenPipeline()).test_client()


@pytest.fixture
def flat():
    return {
        "date": "2026-12-01", "geo_lat": 55.75, "geo_lon": 37.61, "building_type": 2,
        "object_type": 1, "level": 7, "levels": 17, "rooms": 2, "area": 54.0, "kitchen_area": 10.0,
    }
