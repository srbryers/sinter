#!/usr/bin/env bash
set -euo pipefail

# Installs a daily macOS LaunchAgent (`com.sinter.arch-radar`) that runs
# `scripts/sinter-arch-radar.mjs` every morning at 9:00 AM local time,
# saving structured Markdown + JSON architecture gap reports into
# `/Users/sebastianbryers/Development/_artifacts/sinter/arch-radar/`.
#
# Usage:
#   ./scripts/install-arch-radar-schedule.sh [--hour 9] [--minute 0] [--trending 15] [--run-now]

HOUR=9
MINUTE=0
TRENDING=15
RUN_NOW=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hour) HOUR="${2:-9}"; shift 2 ;;
    --minute) MINUTE="${2:-0}"; shift 2 ;;
    --trending) TRENDING="${2:-15}"; shift 2 ;;
    --run-now) RUN_NOW=1; shift ;;
    *) echo "unknown option: $1" >&2; exit 1 ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
NODE_BIN="$(command -v node)"
ARTIFACTS_DIR="/Users/sebastianbryers/Development/_artifacts/sinter/arch-radar"
LOG_DIR="${HOME}/.local/log/sinter"
PLIST_PATH="${HOME}/Library/LaunchAgents/com.sinter.arch-radar.plist"
RUNNER_PATH="${HOME}/.local/bin/sinter-arch-radar-daily.sh"

mkdir -p "$ARTIFACTS_DIR" "$LOG_DIR" "$(dirname "$PLIST_PATH")" "$(dirname "$RUNNER_PATH")"

cat > "$RUNNER_PATH" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:\${HOME}/.local/bin:\${PATH:-}"
cd "${ROOT_DIR}"
"${NODE_BIN}" "${ROOT_DIR}/scripts/sinter-arch-radar.mjs" \
  --trending "${TRENDING}" \
  --hf-repo "nvidia/Nemotron-Labs-Cascade-3-30B-A3B" \
  --out "${ARTIFACTS_DIR}/latest.md" >/dev/null
"${NODE_BIN}" "${ROOT_DIR}/scripts/sinter-arch-radar.mjs" \
  --trending "${TRENDING}" \
  --hf-repo "nvidia/Nemotron-Labs-Cascade-3-30B-A3B" \
  --json \
  --out "${ARTIFACTS_DIR}/latest.json" >/dev/null
echo "[sinter-arch-radar] Completed daily scan at \$(date -u +%Y-%m-%dT%H:%M:%SZ)"
EOF
chmod 755 "$RUNNER_PATH"

cat > "$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>com.sinter.arch-radar</string>
	<key>ProgramArguments</key>
	<array>
		<string>/bin/bash</string>
		<string>${RUNNER_PATH}</string>
	</array>
	<key>StartCalendarInterval</key>
	<dict>
		<key>Hour</key>
		<integer>${HOUR}</integer>
		<key>Minute</key>
		<integer>${MINUTE}</integer>
	</dict>
	<key>StandardOutPath</key>
	<string>${LOG_DIR}/arch-radar.stdout.log</string>
	<key>StandardErrorPath</key>
	<string>${LOG_DIR}/arch-radar.stderr.log</string>
	<key>RunAtLoad</key>
	<false/>
</dict>
</plist>
EOF

launchctl bootout "gui/$(id -u)/com.sinter.arch-radar" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST_PATH"
echo "[install-arch-radar-schedule] Installed com.sinter.arch-radar (daily at ${HOUR}:$(printf '%02d' "$MINUTE"), trending=${TRENDING})"

if [[ "$RUN_NOW" -eq 1 ]]; then
  echo "[install-arch-radar-schedule] Running initial radar scan now..."
  "$RUNNER_PATH"
fi
