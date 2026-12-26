import gzip
import io

import boto3
import pandas as pd
import pytest
from moto import mock_aws
from test_collector import START, FakeApi, client, row, run

from collector.cloud import Cloud, CloudError, cloud_export, cloud_sync, load, push, verify
from collector.export import COLUMNS, build
from collector.storage import Storage


@pytest.fixture
def cloud():
    with mock_aws():
        boto3.client("s3", region_name="us-east-1").create_bucket(Bucket="estate-test")
        yield Cloud(None, "us-east-1", "estate-test", "k", "s")


def csync(api, cloud, **kw):
    return cloud_sync(client(api), cloud, "77", 1, now=START + 86400, limit=10, **kw)


def test_push_then_verify_then_same_export(cloud, tmp_path):
    storage = Storage(tmp_path)
    run(FakeApi([row(i) for i in range(35)]), storage)
    assert not verify(storage, cloud)["ok"]
    assert push(storage, cloud, "77")["listings"] == 35
    assert verify(storage, cloud)["ok"]
    assert push(storage, cloud, "77")["raw_files"] == 0  # повтор не отправляет сырьё заново
    report = cloud_export(cloud)
    df = pd.read_csv(io.BytesIO(gzip.decompress(cloud.get(report["file"]))))
    assert list(df.columns) == COLUMNS
    assert sorted(df["source_id"]) == sorted(build(storage)[0]["source_id"])


def test_verify_finds_lost_objects(cloud, tmp_path):
    storage = Storage(tmp_path)
    run(FakeApi([row(i) for i in range(15)]), storage)
    push(storage, cloud, "77")
    cloud.s3.delete_object(Bucket="estate-test", Key=next(iter(cloud.list("raw/"))))
    assert verify(storage, cloud)["raw_missing"] == 1
    for key in cloud.list("listings/"):
        cloud.s3.delete_object(Bucket="estate-test", Key=key)
    assert verify(storage, cloud)["listings_missing"] == 15


def test_cloud_sync_continues_and_keeps_latest(cloud):
    api = FakeApi([row(i) for i in range(40)])
    assert not csync(api, cloud, max_pages=2)["complete"]
    before = len(api.requests)
    csync(api, cloud)
    assert int(api.requests[before].url.params["timeStart"]) > START
    csync(FakeApi([row(5, minutes=600, cost=9_000_000)]), cloud)
    df = load(cloud)
    assert len(df) == 40
    assert df.set_index("id").loc[5, "price"] == 9_000_000


def test_cursor_is_written_last(cloud, tmp_path, monkeypatch):
    storage = Storage(tmp_path)
    run(FakeApi([row(1)]), storage)

    def fail(key, df):
        raise CloudError("сеть")

    monkeypatch.setattr(cloud, "put_parquet", fail)
    with pytest.raises(CloudError):
        push(storage, cloud, "77")
    assert cloud.cursor("77") is None


def test_missing_settings_and_empty_cloud(cloud):
    with pytest.raises(CloudError, match="S3_SECRET_KEY"):
        Cloud("", "ru-1", "estate-test", "k", "")
    with pytest.raises(CloudError, match="экспорт не создан"):
        cloud_export(cloud)
