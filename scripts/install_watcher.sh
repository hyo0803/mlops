#!/bin/sh
# Ставит/снимает launchd-агент, который запускает estate.update при изменении data/raw/cian.
# ./scripts/install_watcher.sh          — установить
# ./scripts/install_watcher.sh remove   — удалить
set -e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DST="$HOME/Library/LaunchAgents/com.estate.update.plist"

launchctl bootout "gui/$(id -u)/com.estate.update" 2>/dev/null || true
if [ "$1" = "remove" ]; then
  rm -f "$DST"
  echo "watcher удалён"
  exit 0
fi

mkdir -p "$REPO/logs" "$HOME/Library/LaunchAgents"
sed "s|__REPO__|$REPO|g" "$REPO/scripts/launchd/com.estate.update.plist" > "$DST"
plutil -lint "$DST"
launchctl bootstrap "gui/$(id -u)" "$DST"
echo "watcher установлен, лог: $REPO/logs/update.log"
