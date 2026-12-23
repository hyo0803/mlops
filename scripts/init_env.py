"""Первый запуск: создаёт .env из .env.example со случайным APP_TOKEN.

    python scripts/init_env.py

Существующий .env не перезаписывается; если в нём нет токена или стоит change_me,
токен генерируется и дописывается. Токен печатается — его вводят в поле «Токен API».
"""
import re
import secrets
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV, EXAMPLE = ROOT / ".env", ROOT / ".env.example"


def main():
    if not ENV.exists():
        shutil.copy(EXAMPLE, ENV)
        print("создан .env из .env.example")

    text = ENV.read_text(encoding="utf-8")
    match = re.search(r"^APP_TOKEN=(.*)$", text, flags=re.M)
    current = match.group(1).strip() if match else ""
    if current and current != "change_me":
        print(f"APP_TOKEN уже задан: {current}")
        return

    token = secrets.token_urlsafe(24)
    if match:
        text = text[:match.start()] + f"APP_TOKEN={token}" + text[match.end():]
    else:
        text = f"APP_TOKEN={token}\n" + text
    ENV.write_text(text, encoding="utf-8")
    print(f"APP_TOKEN={token}\nвведите его в поле «Токен API» на странице сервиса")


if __name__ == "__main__":
    main()
