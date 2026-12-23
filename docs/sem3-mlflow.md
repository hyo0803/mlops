# Семинар 3. MLflow

Ветка `sem3-mlflow`.

## Что сделано
- Обучение моей модели: `estate/ml/train.py` (RandomForest в sklearn Pipeline),
  признаки — `estate/ml/preprocess.py` (`FeatureEngineer`: 10 исходных полей → 25 признаков).
- Данные — `data/processed/listings.csv` из DVC-пайплайна sem2. Обучение — стадия `train`
  в `dvc.yaml`, гиперпараметры в `params.yaml`, метрики в `metrics.json`.
- Валидация по дизайн-документу: holdout 20% + K-Fold (K=5) на train. Разбиение по дому
  (координаты ~10 м + этажность), чтобы квартиры одного дома не были и в train, и в test.
- Метрики: MAE (основная), MAPE, RMSE, R² в log-шкале; сравнение с baseline (медиана цены).
  Если модель не лучше baseline, она не регистрируется.
- MLflow: параметры, метрики фолдов и holdout, теги `git_commit` и `data_md5` (версия данных
  из `dvc.lock`), график важности признаков, модель в Model Registry (`estate-rf`).
- Champion-gate: каждая новая версия получает alias `challenger`; `champion` — только если
  MAE лучше текущего чемпиона на 1% и MAPE не хуже.
- Код `train.py` из шаблона заменён моим.
- Тесты: `tests/test_train.py`.

## Результат (200 000 объявлений Москвы, 45 375 домов)

| | MAE | MAPE |
|---|---|---|
| K-Fold, среднее | 2,53 млн ₽ | 16,0% |
| Holdout | 2,27 млн ₽ | 15,7% |
| Baseline (медиана) | 6,11 млн ₽ | 44,7% |

## Как запустить
```bash
dvc pull
dvc repro train              # обучение + регистрация в MLflow
dvc metrics show
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001   # http://127.0.0.1:5001 (5000 на macOS занят AirPlay)
dvc exp run -S train.rf.max_depth=10                # эксперимент с другим параметром
```
