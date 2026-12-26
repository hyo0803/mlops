#!/bin/sh
# Запуск всего проекта одной командой.
#   ./start.sh          — поднять сервис, MLflow, Prometheus, Grafana
#   ./start.sh stop     — остановить (данные в volumes сохраняются)
set -e
cd "$(dirname "$0")"

if [ "$1" = "stop" ]; then
  docker compose down
  exit 0
fi

# 1. окружение
if [ ! -x venv/bin/python ]; then
  echo "→ создаю venv и ставлю зависимости (один раз, несколько минут)"
  python3 -m venv venv
  venv/bin/pip install -q -r requirements.txt
fi
PY=venv/bin/python

# 2. токен: если .env нет или токен не задан — создаётся и показывается в окне
had_token=$(grep -s '^APP_TOKEN=' .env | grep -vc 'change_me' || true)
$PY scripts/init_env.py >/dev/null
TOKEN=$(grep '^APP_TOKEN=' .env | cut -d= -f2)
if [ "$had_token" = "0" ] && command -v osascript >/dev/null; then
  osascript -e "display dialog \"Создан токен API (сохранён в .env):

$TOKEN

Вводите его в поле «Токен API» на странице сервиса.\" with title \"estate\" buttons {\"OK\"} default button 1" >/dev/null || true
fi

# 3. данные и модель
[ -f artifact/model.joblib ] || { echo "→ dvc pull"; $PY -m dvc pull -q || {
  echo "Не удалось скачать данные и модель. DVC remote — локальная папка ../dvc-storage рядом с репозиторием:"
  echo "скопируйте её с компьютера автора (см. readme.md, «Первый запуск»)"
  exit 1
}; }

# 4. docker
if ! docker info >/dev/null 2>&1; then
  echo "→ запускаю Docker Desktop"
  open -a Docker 2>/dev/null || { echo "Docker не установлен"; exit 1; }
  i=0; until docker info >/dev/null 2>&1; do i=$((i+1)); [ $i -gt 60 ] && { echo "Docker не поднялся"; exit 1; }; sleep 2; done
fi
docker compose up -d --build

echo "→ жду MLflow"
until curl -sf http://127.0.0.1:5001/health >/dev/null; do sleep 2; done

# 5. пустой MLflow (первый запуск) — обучаю и регистрирую champion
if ! curl -sf "http://127.0.0.1:5001/api/2.0/mlflow/registered-models/alias?name=estate-rf&alias=champion" >/dev/null; then
  echo "→ в MLflow нет модели, обучаю (несколько минут)"
  MLFLOW_TRACKING_URI=http://127.0.0.1:5001 $PY -m dvc repro -f train
  curl -sf -XPOST -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8000/admin/reload >/dev/null || true
fi

cat <<MSG

Готово:
  сервис     http://127.0.0.1:8000   (токен: $TOKEN)
  журнал     http://127.0.0.1:8000/dashboard
  Grafana    http://127.0.0.1:3000   (admin / admin)
  MLflow     http://127.0.0.1:5001
  Prometheus http://127.0.0.1:9090
Остановить: ./start.sh stop
MSG
