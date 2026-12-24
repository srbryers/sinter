#!/usr/bin/env bash
set -euo pipefail

# Install a Developer ID-signed Sinter.app bundle locally on macOS so macOS TCC
# permanently binds Removable Volumes (/Volumes/Vault) permissions to the stable
# Bundle ID + Team ID (`dev.showerthoughts.sinter`, `26V4RK43MW`) across rebuilds.
#
# Usage:
#   ./scripts/install-local.sh [/path/to/sinter-binary]

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BIN_SRC="${1:-${CARGO_TARGET_DIR:-$ROOT_DIR/target}/release/sinter}"

if [[ ! -f "$BIN_SRC" ]]; then
  echo "error: sinter binary not found at $BIN_SRC" >&2
  exit 1
fi

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "error: scripts/install-local.sh is for macOS only." >&2
  exit 1
fi

VER="$("$BIN_SRC" --version 2>/dev/null | awk '{print $2}' || true)"
if [[ -z "$VER" ]]; then
  VER="$(awk -F'"' '/^version = /{print $2; exit}' "$ROOT_DIR/Cargo.toml")"
fi

APP_DIR="${SINTER_APP_DIR:-${HOME}/Applications/Sinter.app}"
APP_BIN="${APP_DIR}/Contents/MacOS/sinter"
LINK_PATH="${HOME}/.local/bin/sinter"
PLIST_PATH="${HOME}/Library/LaunchAgents/com.mahi.sinter-server.plist"
STAGE_APP="$(mktemp -d /tmp/sinter-app-stage.XXXXXX)/Sinter.app"
trap 'rm -rf "$(dirname "$STAGE_APP")"' EXIT

mkdir -p "$STAGE_APP/Contents/MacOS"
install -m 755 "$BIN_SRC" "$STAGE_APP/Contents/MacOS/sinter"

cat > "$STAGE_APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>Sinter</string>
    <key>CFBundleExecutable</key>
    <string>sinter</string>
    <key>CFBundleIdentifier</key>
    <string>dev.showerthoughts.sinter</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Sinter</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>${VER}</string>
    <key>CFBundleVersion</key>
    <string>${VER}</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSRemovableVolumesUsageDescription</key>
    <string>Sinter reads model weights and writes generated media on attached storage volumes.</string>
</dict>
</plist>
EOF

"$ROOT_DIR/scripts/sign-sinter.sh" "$STAGE_APP"

if [[ -f "$PLIST_PATH" ]]; then
  echo "[install-local] Stopping com.mahi.sinter-server..."
  launchctl unload "$PLIST_PATH" 2>/dev/null || true
  sleep 1
fi

mkdir -p "$(dirname "$APP_DIR")" "$(dirname "$LINK_PATH")"
rm -rf "$APP_DIR"
mv "$STAGE_APP" "$APP_DIR"
ln -sfn "$APP_BIN" "$LINK_PATH"
codesign --verify --deep --strict "$APP_DIR"

if [[ -f "$PLIST_PATH" ]]; then
  # Point ProgramArguments[0] directly at Sinter.app/Contents/MacOS/sinter and bind
  # AssociatedBundleIdentifiers so macOS TCC ties Vault access to dev.showerthoughts.sinter.
  /usr/libexec/PlistBuddy -c "Set :ProgramArguments:0 $APP_BIN" "$PLIST_PATH"
  if /usr/libexec/PlistBuddy -c "Print :AssociatedBundleIdentifiers" "$PLIST_PATH" >/dev/null 2>&1; then
    /usr/libexec/PlistBuddy -c "Delete :AssociatedBundleIdentifiers" "$PLIST_PATH"
  fi
  /usr/libexec/PlistBuddy -c "Add :AssociatedBundleIdentifiers array" "$PLIST_PATH"
  /usr/libexec/PlistBuddy -c "Add :AssociatedBundleIdentifiers:0 string dev.showerthoughts.sinter" "$PLIST_PATH"

  echo "[install-local] Reloading com.mahi.sinter-server with Sinter.app (${VER})..."
  launchctl load "$PLIST_PATH"
  for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
    if curl -fsS http://127.0.0.1:8089/v1/models >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
  echo "[install-local] Live :8089 /health:"
  curl -fsS http://127.0.0.1:8089/health || true
  echo ""
fi

echo "[install-local] Installed signed Sinter.app (${VER}) -> $APP_DIR (symlink $LINK_PATH)"
