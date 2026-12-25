"""Обновление данных и модели одной командой.

    python -m estate.update            # проверить новые выгрузки и, если есть, всё пересобрать
    python -m estate.update --push     # плюс git push коммита с новыми версиями данных

Шаги:
  1. дождаться, пока файлы в data/raw/cian/ перестанут меняться (браузер докачивает выгрузку);
  2. dvc add data/raw/cian; если ничего не изменилось — выход;
  3. dvc repro: inpars, cian → validate (плохая партия останавливает всё) → build → train → rag_index;
  4. если новая модель стала champion — POST /admin/reload в запущенные сервисы;
  5. dvc push + git commit указателей DVC и метрик.
Запускается вручную; новую версию датасета сначала выбирают: python -m estate.data.inpars --pin-latest.
"""
import argparse
import fcntl
import json
import logging
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/cian"
TRACKED = ["data/raw/cian.dvc", "params.yaml", "dvc.lock", "metrics.json",
           "reports/cian_batch.json", "reports/inpars_batch.json"]
TEMP_SUFFIXES = (".crdownload", ".part", ".download", ".tmp")

log = logging.getLogger("estate.update")


class UpdateError(RuntimeError):
    pass


def setup_logging():
    (ROOT / "logs").mkdir(exist_ok=True)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(ROOT / "logs/update.log")):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    log.setLevel(logging.INFO)


def snapshot(folder):
    return {p.name: (p.stat().st_size, p.stat().st_mtime) for p in folder.glob("*") if p.is_file()}


def wait_until_stable(folder, quiet_sec=10, timeout_sec=600, sleep=time.sleep):
    """Ждёт, пока выгрузки докачаются: нет временных файлов и снимок папки не меняется."""
    deadline = time.monotonic() + timeout_sec
    previous = None
    while time.monotonic() < deadline:
        current = snapshot(folder)
        downloading = [n for n in current if n.endswith(TEMP_SUFFIXES)]
        if current == previous and not downloading:
            return current
        previous = current
        sleep(quiet_sec)
    raise UpdateError("файлы в data/raw/cian продолжают меняться дольше 10 минут")


def run(cmd, check=True):
    log.info("$ %s", " ".join(cmd))
    # Стадии в dvc.yaml вызывают просто python: он должен быть тем же, что запустил обновление
    env = {**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"}
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
    output = (proc.stdout + proc.stderr).strip()
    for line in output.splitlines():
        log.info("  %s", line)
    if check and proc.returncode != 0:
        raise UpdateError(f"команда завершилась с ошибкой: {' '.join(cmd)}")
    return proc


def dvc(*args, check=True):
    return run([sys.executable, "-m", "dvc", *args], check=check)


def check_mlflow(uri):
    if not uri or not uri.startswith("http"):
        return
    try:
        urllib.request.urlopen(f"{uri.rstrip('/')}/health", timeout=5)
    except (urllib.error.URLError, OSError) as exc:
        raise UpdateError(
            f"MLflow недоступен по {uri} ({exc}). Запустите: docker compose up -d mlflow"
        ) from exc


def pipeline_changed():
    out = dvc("status", "--json").stdout.strip() or "{}"
    return json.loads(out) != {}


def read_json(path):
    path = ROOT / path
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def reload_services(urls, token):
    for url in urls:
        req = urllib.request.Request(f"{url.rstrip('/')}/admin/reload", method="POST",
                                     headers={"Authorization": f"Bearer {token}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                log.info("сервис %s: %s", url, resp.read().decode())
        except urllib.error.HTTPError as exc:
            log.warning("сервис %s ответил %s: %s", url, exc.code, exc.read().decode()[:200])
        except (urllib.error.URLError, OSError):
            log.info("сервис %s не запущен — подхватит модель при старте", url)


def commit_message(batch, gate):
    role = "champion" if gate.get("promoted") else "challenger"
    return (f"update data: cian {batch.get('rows', 0)} listings, "
            f"model v{gate.get('model_version', '?')} {role}")


def commit(message, push):
    changed = run(["git", "status", "--porcelain", "--", *TRACKED]).stdout.strip()
    if not changed:
        log.info("в git нечего коммитить")
        return
    run(["git", "add", "--", *[p for p in TRACKED if (ROOT / p).exists()]])
    run(["git", "commit", "-m", message, "--", *[p for p in TRACKED if (ROOT / p).exists()]])
    if push:
        run(["git", "push"])


def notify(title, text):
    """Уведомление macOS — полезно, когда обновление запущено автоматически."""
    if sys.platform == "darwin":
        script = f'display notification {json.dumps(text)} with title {json.dumps(title)}'
        subprocess.run(["osascript", "-e", script], capture_output=True)


def update(push=False, wait=True):
    load_dotenv(ROOT / ".env")
    if wait:
        wait_until_stable(RAW)
    check_mlflow(os.getenv("MLFLOW_TRACKING_URI"))

    dvc("add", "data/raw/cian")
    if not pipeline_changed():
        log.info("новых данных нет — пайплайн актуален")
        return None

    dvc("repro")
    batch, gate = read_json("reports/cian_batch.json"), read_json("metrics.json").get("gate", {})
    test = read_json("metrics.json").get("test", {})
    log.info("партия: %s", batch)
    log.info("модель v%s: MAE %.2f млн, MAPE %.1f%%, champion: %s", gate.get("model_version"),
             test.get("mae", 0) / 1e6, test.get("mape", 0), bool(gate.get("promoted")))

    if gate.get("promoted"):
        default = "http://127.0.0.1:8000,http://127.0.0.1:5050"
        urls = [u for u in os.getenv("SERVICE_URLS", default).split(",") if u]
        reload_services(urls, os.getenv("APP_TOKEN", ""))

    dvc("push")
    message = commit_message(batch, gate)
    commit(message, push)
    return message


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--push", action="store_true", help="git push после коммита")
    ap.add_argument("--no-wait", action="store_true", help="не ждать окончания загрузки файлов")
    args = ap.parse_args()
    setup_logging()

    lock = open(ROOT / "logs/update.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log.info("обновление уже идёт — выхожу")
        return 0

    try:
        message = update(push=args.push or os.getenv("AUTO_PUSH") == "1", wait=not args.no_wait)
    except UpdateError as exc:
        log.error("%s", exc)
        notify("Обновление модели: ошибка", str(exc)[:200])
        return 1
    if message:
        notify("Обновление модели", message)
    return 0


if __name__ == "__main__":
    sys.exit(main())
