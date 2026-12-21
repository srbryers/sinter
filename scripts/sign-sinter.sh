#!/usr/bin/env bash
set -euo pipefail

# Canonical macOS Developer ID code-signing helper for Sinter.
# Always signs with a stable bundle identifier (`dev.showerthoughts.sinter`) and
# hardened runtime + Apple timestamp so macOS TCC (Removable Volumes, etc.)
# stays permanently valid across rebuilds and releases — never ad-hoc.
#
# Usage:
#   ./scripts/sign-sinter.sh /path/to/sinter

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <binary-path>" >&2
  exit 1
fi

BIN_PATH="$1"
if [[ ! -f "$BIN_PATH" ]]; then
  echo "error: binary not found: $BIN_PATH" >&2
  exit 1
fi

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "[sign-sinter] Non-macOS host ($(uname -s)); skipping macOS codesign."
  exit 0
fi

IDENTIFIER="${SINTER_SIGN_IDENTIFIER:-dev.showerthoughts.sinter}"
IDENTITY="${SINTER_SIGN_IDENTITY:-}"

if [[ -z "$IDENTITY" ]]; then
  # Prefer Developer ID Application: Attribute LLC (26V4RK43MW), otherwise any Developer ID Application cert.
  IDENTITY="$(
    security find-identity -v -p codesigning 2>/dev/null \
      | awk -F'"' '/Developer ID Application: Attribute LLC/{print $2; exit}'
  )"
fi
if [[ -z "$IDENTITY" ]]; then
  IDENTITY="$(
    security find-identity -v -p codesigning 2>/dev/null \
      | awk -F'"' '/Developer ID Application:/{print $2; exit}'
  )"
fi

if [[ -z "$IDENTITY" ]]; then
  echo "error: no 'Developer ID Application' signing identity found in keychain." >&2
  echo "Refusing to fall back to ad-hoc signing (set SINTER_SIGN_IDENTITY to override)." >&2
  exit 1
fi

echo "[sign-sinter] Signing $BIN_PATH with '$IDENTITY' (id=$IDENTIFIER)..."
codesign \
  --force \
  --sign "$IDENTITY" \
  --identifier "$IDENTIFIER" \
  --options runtime \
  --timestamp \
  "$BIN_PATH"

codesign --verify --strict --verbose=2 "$BIN_PATH"
echo "[sign-sinter] Verified strict Developer ID signature on $BIN_PATH."
