import gzip
import io

import pandas as pd
import pytest
import yaml

from estate.data import inpars
from estate.data.schema import COLUMNS


class FakeS3:
    def __init__(self, objects):
        self.objects = objects

    def get_paginator(self, name):
        return self

    def paginate(self, Bucket, Prefix):
        for key in self.objects:  # по одному ключу на страницу
            yield {"Contents": [{"Key": key}]} if key.startswith(Prefix) else {}

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}


def csv_gz(columns):
    return gzip.compress(pd.DataFrame([{c: 1 for c in columns}]).to_csv(index=False).encode())


def test_latest_export():
    s3 = FakeS3({"exports/listings-20261225T1Z.csv.gz": b"", "exports/listings-20270101T1Z.csv.gz": b"",
                 "exports/quality-20270201T1Z.json": b""})
    assert inpars.latest(s3, "b") == "exports/listings-20270101T1Z.csv.gz"
    with pytest.raises(RuntimeError, match="cloud-export"):
        inpars.latest(FakeS3({}), "b")


def test_fetch_checks_columns():
    s3 = FakeS3({"ok": csv_gz([*COLUMNS, "extra"]), "bad": csv_gz([c for c in COLUMNS if c != "price"])})
    assert list(inpars.fetch(s3, "b", "ok").columns) == COLUMNS
    with pytest.raises(RuntimeError, match="price"):
        inpars.fetch(s3, "b", "bad")


def test_pin_changes_only_export(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text("train:\n  a: 1  # важно\n\ninpars:\n  export: old  # версия\n\nvalidate:\n  b: 2\n")
    inpars.pin("exports/new.csv.gz", path)
    assert yaml.safe_load(path.read_text()) == {
        "train": {"a": 1}, "inpars": {"export": "exports/new.csv.gz"}, "validate": {"b": 2}}
    assert "# важно" in path.read_text() and "# версия" in path.read_text()
