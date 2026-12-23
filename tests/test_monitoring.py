import numpy as np

from service import monitoring
from tests.conftest import REFERENCE


def rec(status=200, latency=10.0, area=54.0, price=15e6):
    return {"status_code": status, "latency_ms": latency, "price": price if status == 200 else None,
            "features": {"area": area}}


def test_summary_counts_errors_and_p95():
    records = [rec(latency=float(i)) for i in range(1, 101)] + [rec(500), rec(400)]
    s = monitoring.summary(records)
    assert s["total"] == 102
    assert s["errors_5xx"] == 1
    assert s["errors_4xx"] == 1
    assert round(s["latency_p95"], 2) == 95.05


def test_summary_empty():
    s = monitoring.summary([])
    assert s["total"] == 0
    assert s["latency_p95"] is None


def test_psi_is_small_for_same_distribution():
    rng = np.random.default_rng(0)
    edges = REFERENCE["area"]["edges"]
    share = REFERENCE["area"]["share"]
    values = np.concatenate([rng.uniform(edges[i], edges[i + 1], int(s * 1000)) for i, s in enumerate(share)])
    assert monitoring.psi(values, REFERENCE["area"]) < monitoring.PSI_WARN


def test_drift_detected_when_requests_shift():
    records = [rec(area=200.0) for _ in range(50)]
    row = monitoring.drift(records, REFERENCE)[0]
    assert row["status"] == "дрейф"
    assert row["requests_mean"] == 200.0


def test_drift_needs_enough_requests():
    row = monitoring.drift([rec() for _ in range(5)], REFERENCE)[0]
    assert row["psi"] is None
    assert row["status"] == "мало данных"
