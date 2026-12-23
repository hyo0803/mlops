"""Метрики дашборда по журналу запросов: latency p95, доля ошибок, дрейф признаков."""
import numpy as np

PSI_WARN = 0.1
PSI_ALERT = 0.25


def psi(values, ref):
    """Population Stability Index между запросами и train по децилям train."""
    edges = np.asarray(ref["edges"], float)
    expected = np.asarray(ref["share"], float)
    counts, _ = np.histogram(np.clip(values, edges[0], edges[-1]), bins=edges)
    actual = counts / counts.sum()
    expected, actual = np.clip(expected, 1e-4, None), np.clip(actual, 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift(records, reference, min_requests=30):
    feats = [r["features"] for r in records if r["status_code"] == 200 and r["features"]]
    result = []
    for name, ref in (reference or {}).items():
        values = np.array([f[name] for f in feats if f.get(name) is not None], float)
        row = {"feature": name, "n": len(values), "train_mean": ref["mean"],
               "requests_mean": float(values.mean()) if len(values) else None,
               "psi": None, "status": "мало данных"}
        if len(values) >= min_requests:
            row["psi"] = psi(values, ref)
            row["status"] = ("дрейф" if row["psi"] >= PSI_ALERT
                             else "внимание" if row["psi"] >= PSI_WARN else "норма")
        result.append(row)
    return result


def summary(records):
    n = len(records)
    latencies = [r["latency_ms"] for r in records if r["status_code"] == 200 and r["latency_ms"] is not None]
    prices = [r["price"] for r in records if r["price"] is not None]
    return {
        "total": n,
        "errors_5xx": sum(r["status_code"] >= 500 for r in records),
        "errors_4xx": sum(400 <= r["status_code"] < 500 for r in records),
        "error_rate_5xx": (sum(r["status_code"] >= 500 for r in records) / n) if n else 0.0,
        "latency_p50": float(np.percentile(latencies, 50)) if latencies else None,
        "latency_p95": float(np.percentile(latencies, 95)) if latencies else None,
        "avg_price": float(np.mean(prices)) if prices else None,
    }
