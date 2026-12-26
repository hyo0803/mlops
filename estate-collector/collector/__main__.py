"""Командная строка: python -m collector check | sync | export | serve | cloud-*"""
import argparse
import json
import logging
import sys

from collector.config import get_config
from collector.export import build
from collector.inpars import InparsClient, InparsError
from collector.storage import Storage
from collector.sync import SyncBusy, sync


def show(data):
    print(json.dumps(data, ensure_ascii=False, indent=2))


def run_cloud(args, config):
    from collector import cloud as c
    cloud = c.Cloud.from_config(config)
    if args.cmd == "cloud-check":
        result = c.check(cloud)
        show(result)
        if result["public"]:
            print("ВНИМАНИЕ: контейнер публичный. Сделайте его приватным до загрузки данных.", file=sys.stderr)
            return 1
    elif args.cmd == "cloud-push":
        show(c.push(Storage(config.data_dir), cloud, config.region_id))
    elif args.cmd == "cloud-verify":
        result = c.verify(Storage(config.data_dir), cloud)
        show(result)
        return 0 if result["ok"] else 1
    elif args.cmd == "cloud-sync":
        show(c.cloud_sync(InparsClient(config.inpars_token), cloud, config.region_id,
                          config.backfill_days, args.max_pages))
    else:
        show(c.cloud_export(cloud, args.date_from))
    return 0


def main():
    ap = argparse.ArgumentParser(prog="collector")
    cmd = ap.add_subparsers(dest="cmd", required=True)
    cmd.add_parser("check", help="проверить токен и подписку")
    p = cmd.add_parser("sync", help="загрузить новые объявления")
    p.add_argument("--max-pages", type=int, help="остановиться после N страниц (пробный запуск)")
    p = cmd.add_parser("export", help="CSV в формате estate и отчёт о качестве")
    p.add_argument("--out", default="data/export/listings.csv")
    p.add_argument("--from", dest="date_from", help="дата YYYY-MM-DD")
    p = cmd.add_parser("serve", help="HTTP API и загрузка по расписанию")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8100)
    cmd.add_parser("cloud-check", help="проверить доступ к S3")
    cmd.add_parser("cloud-push", help="отправить локальные данные в S3")
    cmd.add_parser("cloud-verify", help="сверить локальные данные с S3")
    p = cmd.add_parser("cloud-sync", help="загрузить новое сразу в S3, без локального хранилища")
    p.add_argument("--max-pages", type=int)
    p = cmd.add_parser("cloud-export", help="собрать в S3 датасет для estate")
    p.add_argument("--from", dest="date_from", help="дата YYYY-MM-DD")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    config = get_config()
    try:
        if args.cmd == "check":
            show(InparsClient(config.inpars_token).subscriptions())
        elif args.cmd == "sync":
            show(sync(InparsClient(config.inpars_token), Storage(config.data_dir), config.region_id,
                      config.backfill_days, args.max_pages))
        elif args.cmd == "export":
            from pathlib import Path
            df, report = build(Storage(config.data_dir), args.date_from)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(args.out, index=False)
            show({**report, "file": args.out})
        elif args.cmd.startswith("cloud-"):
            return run_cloud(args, config)
        else:
            import uvicorn

            from collector.app import create_app
            uvicorn.run(create_app(config), host=args.host, port=args.port)
    except (InparsError, SyncBusy, RuntimeError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Остановлено. Следующий запуск продолжит с этого места.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
