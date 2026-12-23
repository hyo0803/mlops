"""Загрузка модели: MLflow Registry (alias champion) или локальный artifact/model.joblib."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from estate.data.schema import FEATURES


@dataclass(frozen=True)
class ModelBundle:
    pipeline: Any
    metadata: dict
    version: str


def load_model(model_path=None, model_name=None, alias="champion", tracking_uri=None):
    if model_name:
        import mlflow
        from mlflow import MlflowClient

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mv = MlflowClient().get_model_version_by_alias(model_name, alias)
        pipeline = mlflow.sklearn.load_model(f"models:/{model_name}/{mv.version}")
        metadata = mlflow.artifacts.load_dict(f"runs:/{mv.run_id}/metadata.json")
        version = f"{model_name}@{alias}/v{mv.version}"
    else:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"нет файла модели {path}, выполните dvc pull")
        bundle = joblib.load(path)
        pipeline, metadata = bundle["pipeline"], bundle["metadata"]
        version = f"local/{metadata.get('git_commit', 'unknown')[:7]}"

    if metadata.get("features") != FEATURES:
        raise ValueError("признаки модели не совпадают с контрактом API")
    if metadata.get("target_transform") != "log1p":
        raise ValueError("модель должна предсказывать log1p(цены)")
    return ModelBundle(pipeline=pipeline, metadata=metadata, version=version)
