# Семинар 4. Мониторинг и CI/CD

Ветка `sem4-monitoring-ci`.

## Сервис
Flask-сервис шаблона заменён моим (`service/`):
- `POST /api/numbers` — прогноз цены по 10 признакам, `POST /api/numbers/batch` — до 1000 квартир;
  нужен заголовок `Authorization: Bearer <APP_TOKEN>`;
- `GET /health`, `GET /ready` — проверки для Docker;
- `GET /` — форма, `GET /dashboard` — мониторинг;
- вход проверяется pydantic-схемой (`service/contracts.py`): диапазоны, этаж ≤ этажности,
  кухня < площади, лишние поля запрещены; ошибка → 400 с текстом;
- модель: локальный `artifact/model.joblib` (из DVC) или MLflow Registry по alias `champion`;
- токен из `.env` обязателен, значение `change_me` сервис не примет;
- каждый запрос (и успешный, и с ошибкой) пишется в журнал: PostgreSQL в Docker, SQLite локально.

## Мониторинг: Prometheus + Grafana
- сервис отдаёт метрики на `/metrics` (`service/metrics.py`):
  `estate_http_requests_total{endpoint,status}`, гистограмма `estate_request_latency_seconds`,
  гистограмма прогнозов `estate_predicted_price_rub`, `estate_feature_psi{feature}` — дрейф признаков;
- Prometheus собирает их раз в 15 с (`monitoring/prometheus.yml`);
- Grafana поднимается с готовым источником данных и дашбордом из репозитория
  (`monitoring/grafana/`): запросы за час, latency p95, доля 5xx, макс. PSI, графики запросов
  по статусам, p50/p95, PSI по признакам, средний прогноз.

## Журнал запросов (`/dashboard`)
Prometheus хранит агрегаты, поэтому отдельные запросы смотрю на встроенной странице:
- число запросов, latency p50/p95, доля ошибок 5xx, число невалидных запросов (4xx), средний прогноз;
- дрейф входных данных: PSI по `area`, `rooms`, `level`, `levels`, `kitchen_area` между запросами
  и обучающей выборкой. Эталонные децили считаются при обучении и хранятся в метаданных модели;
  PSI < 0.1 — норма, ≥ 0.25 — дрейф;
- последние 50 запросов.

## CI/CD (`.github/workflows/ci.yml`)
При push и pull request в `main`: ruff → pytest → сборка Docker-образа.

Проверила весь стек в Docker: сервис пишет журнал в PostgreSQL, Prometheus видит цель `estate-api`,
дашборд Grafana показывает данные.

## Docker
```bash
dvc pull                          # модель
echo "APP_TOKEN=мой-токен" > .env
docker compose up --build
```
- сервис: http://127.0.0.1:8000 (журнал — `/dashboard`)
- Grafana: http://127.0.0.1:3000 (admin / пароль из `GRAFANA_PASSWORD`, по умолчанию admin)
- Prometheus: http://127.0.0.1:9090
Локально без Docker: `python -m service.app` → http://127.0.0.1:5050.

## Что нашла при проверке прогнозов
Квартира в ЦАО получалась дешевле, чем в ЮАО. Причина в данных: ~12 тыс. объявлений Kaggle
без точного адреса стоят в одной точке у Красной площади с ценами «средней по Москве».
Адаптер Kaggle теперь их отбрасывает, модель переобучена.

| | MAE | MAPE |
|---|---|---|
| Holdout после очистки | 2,62 млн ₽ | 16,1% |
| Baseline (медиана) | 6,60 млн ₽ | 46,3% |

Метрики не сравнимы с прошлым запуском напрямую: изменился сам датасет. Поэтому champion-gate
оставил прежнюю версию в MLflow, а новая получила alias `challenger`.

## Тесты
`tests/test_api.py`, `tests/test_monitoring.py`.
