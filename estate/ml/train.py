"""Обучение RandomForest на data/processed/listings.csv с трекингом в MLflow.

    python -m estate.ml.train

- holdout 20% и K-Fold (K=5) на train строятся по дому, чтобы квартиры
  одного дома не попадали одновременно в train и test;
- основная метрика MAE, дополнительно MAPE, RMSE, R2 (в log-шкале);
- baseline — константа-медиана цены по train;
- в MLflow пишутся параметры, метрики, хеш коммита и версия данных DVC,
  модель регистрируется; alias champion получает только лучшая модель.
"""
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import joblib
from dotenv import load_dotenv
import mlflow
import numpy as np
import pandas as pd
import sklearn
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline

from estate.data.schema import FEATURES, TARGET
from estate.ml.preprocess import ENGINEERED_FEATURES, FeatureEngineer

EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "estate-price")
REGISTRY_NAME = os.getenv("MLFLOW_MODEL_NAME", "estate-rf")
MODEL_PATH = Path("artifact/model.joblib")
METRICS_PATH = Path("metrics.json")
# Типы, которые MLflow (skops) должен явно признать доверенными: оба наши
TRUSTED_TYPES = ["estate.ml.preprocess.FeatureEngineer", "sklearn.tree._tree.Tree"]


def load_params(path="params.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["train"]


def house_key(df):
    """Ключ дома: координаты с точностью ~10 м + этажность."""
    return (
        df["geo_lat"].round(4).astype(str) + "_"
        + df["geo_lon"].round(4).astype(str) + "_"
        + df["levels"].astype(int).astype(str)
    )


def build_pipeline(rf_params, random_state):
    return Pipeline([
        ("features", FeatureEngineer(random_state=random_state)),
        ("model", RandomForestRegressor(**rf_params, n_jobs=-1, random_state=random_state)),
    ])


def metrics(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2_log": float(r2_score(np.log1p(y_true), np.log1p(np.maximum(y_pred, 0)))),
    }


def fit_predict(pipe, X_train, y_train, X_eval):
    """Обучение на log1p(цены) с отсечением выбросов по train, прогноз в рублях."""
    lo, hi = np.quantile(y_train, [0.01, 0.99])
    pipe.fit(X_train, np.log1p(np.clip(y_train, lo, hi)))
    return np.expm1(pipe.predict(X_eval))


# Признаки, по которым сервис следит за дрейфом входных данных
DRIFT_FEATURES = ["area", "rooms", "level", "levels", "kitchen_area"]


def reference_stats(X_train):
    """Эталон для мониторинга дрейфа: границы децилей и доли train по ним."""
    ref = {}
    for col in DRIFT_FEATURES:
        values = X_train[col].dropna().to_numpy(float)
        edges = np.unique(np.quantile(values, np.linspace(0, 1, 11)))
        counts, _ = np.histogram(np.clip(values, edges[0], edges[-1]), bins=edges)
        ref[col] = {
            "edges": edges.tolist(),
            "share": (counts / counts.sum()).tolist(),
            "mean": float(values.mean()),
        }
    return ref


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def dvc_data_md5(data_path, lock_path="dvc.lock"):
    """md5 файла данных из dvc.lock — версия данных, на которой учились."""
    if not os.path.exists(lock_path):
        return "unknown"
    with open(lock_path, encoding="utf-8") as f:
        lock = yaml.safe_load(f)
    for stage in lock.get("stages", {}).values():
        for out in stage.get("outs", []):
            if out["path"] == data_path:
                return out["md5"]
    return "unknown"


def should_promote(new, champion, min_gain):
    """Champion меняется, только если MAE лучше на min_gain и MAPE не хуже."""
    if champion is None:
        return True
    return (
        new["mae"] < champion["mae"] * (1 - min_gain)
        and new["mape"] <= champion["mape"]
    )


def evaluate_champion(client, X_test, y_test, load_model=None):
    """Текущий champion на ТОМ ЖЕ holdout, что и кандидат: честное сравнение.

    Возвращает (версия, метрики) или (None, None), если чемпиона нет. Если чемпиона
    не удаётся применить к новым данным (другой набор признаков и т.п.), он считается
    устаревшим и метрики не возвращаются — кандидат его заменит.
    """
    try:
        mv = client.get_model_version_by_alias(REGISTRY_NAME, "champion")
    except MlflowException:
        return None, None
    try:
        load_model = load_model or mlflow.sklearn.load_model
        champion = load_model(f"models:/{REGISTRY_NAME}/{mv.version}")
        pred = np.expm1(champion.predict(X_test))
    except Exception as exc:  # noqa: BLE001 — любая несовместимость = устаревший чемпион
        print(f"  champion v{mv.version} не применяется к новым данным: {exc}")
        return mv.version, None
    return mv.version, metrics(y_test, pred)


def importance_figure(pipe):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    imp = pipe.named_steps["model"].feature_importances_
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.barh(np.array(ENGINEERED_FEATURES)[order], imp[order])
    ax.set_title("RandomForest feature importances")
    fig.tight_layout()
    return fig


def train(params):
    rs = params["random_state"]
    df = pd.read_csv(params["data"])
    if params.get("max_rows") and len(df) > params["max_rows"]:
        df = df.sample(params["max_rows"], random_state=rs)
    df = df.reset_index(drop=True)
    X, y, groups = df[FEATURES], df[TARGET].to_numpy(float), house_key(df)
    print(f"данные: {len(df):,} строк, домов: {groups.nunique():,}")

    split = GroupShuffleSplit(n_splits=1, test_size=params["test_size"], random_state=rs)
    train_idx, test_idx = next(split.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # K-Fold по домам на train
    cv = []
    for k, (tr, va) in enumerate(GroupKFold(n_splits=params["n_folds"]).split(
            X_train, y_train, groups.iloc[train_idx])):
        pred = fit_predict(build_pipeline(params["rf"], rs),
                           X_train.iloc[tr], y_train[tr], X_train.iloc[va])
        cv.append(metrics(y_train[va], pred))
        print(f"  fold {k + 1}: MAE {cv[-1]['mae'] / 1e6:.2f} млн, MAPE {cv[-1]['mape']:.1f}%")
    cv_mean = {k: float(np.mean([m[k] for m in cv])) for k in cv[0]}
    cv_std = {k: float(np.std([m[k] for m in cv])) for k in cv[0]}

    # Финальная модель на всём train, проверка на holdout
    pipe = build_pipeline(params["rf"], rs)
    test = metrics(y_test, fit_predict(pipe, X_train, y_train, X_test))
    baseline = metrics(y_test, np.full(len(y_test), np.median(y_train)))
    beats_baseline = test["mae"] < baseline["mae"]
    print(f"holdout: MAE {test['mae'] / 1e6:.2f} млн, MAPE {test['mape']:.1f}% | "
          f"baseline MAE {baseline['mae'] / 1e6:.2f} млн")
    if not beats_baseline:
        raise RuntimeError("модель не лучше baseline_const — не регистрируем")

    result = {"cv_mean": cv_mean, "cv_std": cv_std, "test": test, "baseline": baseline}

    metadata = {
        "model_name": REGISTRY_NAME,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "features": FEATURES,
        "engineered_features": ENGINEERED_FEATURES,
        "target_transform": "log1p",
        "metrics": result,
        "params": params,
        "git_commit": git_commit(),
        "data_md5": dvc_data_md5(params["data"]),
        "reference": reference_stats(X_train),
        "sklearn_version": sklearn.__version__,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "metadata": metadata}, MODEL_PATH, compress=3)

    result["gate"] = log_to_mlflow(pipe, params, result, metadata, X_test, y_test)
    METRICS_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def log_to_mlflow(pipe, params, result, metadata, X_test, y_test):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001"))
    mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()
    # Чемпиона оцениваем до регистрации кандидата, на том же holdout
    old_version, old = evaluate_champion(client, X_test, y_test)

    with mlflow.start_run(run_name=f"rf_depth{params['rf']['max_depth']}") as run:
        mlflow.log_params({**{f"rf_{k}": v for k, v in params["rf"].items()},
                           "max_rows": params["max_rows"], "test_size": params["test_size"],
                           "n_folds": params["n_folds"], "split": "group_by_house"})
        mlflow.set_tags({"git_commit": metadata["git_commit"],
                         "data_md5": metadata["data_md5"], "data_path": params["data"]})
        for group in ("cv_mean", "cv_std", "test", "baseline"):
            mlflow.log_metrics({f"{group}_{k}": v for k, v in result[group].items()})
        if old is not None:
            mlflow.log_metrics({f"champion_{k}": v for k, v in old.items()})
        mlflow.log_dict(metadata, "metadata.json")
        mlflow.log_figure(importance_figure(pipe), "feature_importances.png")
        info = mlflow.sklearn.log_model(pipe, name="model", input_example=X_test.head(3),
                                        registered_model_name=REGISTRY_NAME,
                                        skops_trusted_types=TRUSTED_TYPES)

    version = int(info.registered_model_version)
    promote = should_promote(result["test"], old, params["min_gain_mae"])
    client.set_registered_model_alias(REGISTRY_NAME, "challenger", version)
    if promote:
        client.set_registered_model_alias(REGISTRY_NAME, "champion", version)
    if old is not None:
        print(f"  champion v{old_version} на том же holdout: MAE {old['mae'] / 1e6:.2f} млн, "
              f"MAPE {old['mape']:.1f}%")
    print(f"MLflow run {run.info.run_id}: {REGISTRY_NAME} v{version}, "
          f"champion до: v{old_version}, стала champion: {promote}")
    return {"model_version": version, "champion_before": int(old_version or 0),
            "promoted": int(promote)}


if __name__ == "__main__":
    load_dotenv()
    train(load_params())
