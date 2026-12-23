# Автообновление данных и модели

Раньше после новой выгрузки с Циана я вручную запускал `dvc add`, `dvc repro`, смотрел метрики и перезапускал сервис. Теперь это делает одна команда:

```bash
python -m estate.update            # ждёт, пока файлы в data/raw/cian перестанут меняться
python -m estate.update --no-wait  # сразу
python -m estate.update --push     # в конце ещё git push (или AUTO_PUSH=1 в .env)
```

## Что происходит по шагам

1. Жду, пока выгрузка докачается (10 с без изменений, `.crdownload/.part` игнорирую).
2. Проверяю, что MLflow доступен (`MLFLOW_TRACKING_URI`, по умолчанию http://127.0.0.1:5001).
3. `dvc add data/raw/cian`. Если `dvc status` пустой, значит новых данных нет, и я выхожу.
4. `dvc repro`. В пайплайне появилась стадия `validate`: она проверяет партию Циана
   (доля геокодированных ≥ 0.7, доля валидных ≥ 0.6, медиана цены в разумных пределах, пороги в `params.yaml`).
   Если партия плохая, пайплайн падает и модель не переобучается. Отчёт лежит в `reports/cian_batch.json`.
5. В `train` новая модель и текущий champion считаются **на одном и том же holdout**.
   Новая становится champion, только если её MAE строго лучше. Иначе она остаётся challenger.
   Результат записывается в `metrics.json` → `gate`.
6. Если champion сменился, вызываю `POST /admin/reload` у сервисов из `SERVICE_URLS`,
   и они без перезапуска подтягивают новую модель из MLflow. Если загрузка не удалась, остаётся старая модель.
7. `dvc push`, коммит `data/raw/cian.dvc`, `dvc.lock`, `metrics.json`, `reports/cian_batch.json`
   с сообщением вида `update data: cian 200 listings, model v3 champion`.
8. Уведомление macOS и лог в `logs/update.log`. Два запуска одновременно не пойдут: стоит lock-файл.

## Автозапуск по папке (macOS, launchd)

```bash
./scripts/install_watcher.sh          # установить
./scripts/install_watcher.sh remove   # удалить
```

Агент `com.estate.update` следит за `data/raw/cian`: положил туда новый xlsx, и через минуту всё обновилось само.
Логи: `logs/update.log`, `logs/launchd.err`.

## MLflow-сервер

В `compose.yaml` добавлен сервис `mlflow` (sqlite + артефакты в volume `mlflow-data`, порт 5001;
5000 на macOS занят AirPlay). API в контейнере берёт модель `estate-rf@champion` оттуда.
Если `MLFLOW_MODEL_NAME` не задан или MLflow недоступен, сервис грузит `artifact/model.joblib`.

Первый раз нужно зарегистрировать модель в пустом сервере:
```bash
docker compose up -d mlflow
dvc repro -f train
```

## Проверка

- первый `train` в пустой MLflow → v1, стала champion;
- повторный `train` на тех же данных → v2 с тем же MAE, **не** стала champion (гейт работает);
- `python -m estate.update --no-wait` без новых данных → «новых данных нет», выход;
- `POST /admin/reload` в контейнере → `estate-rf@champion/v1` загружена из MLflow.

## Чего не хватает до настоящего прода

Расписание вместо launchd (Airflow/cron на сервере), отдельный staging-прогон перед сменой champion,
алерты Grafana на дрейф и ошибки, хранение секретов не в `.env`, несколько реплик сервиса за балансировщиком.
