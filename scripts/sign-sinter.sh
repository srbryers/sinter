#!/usr/bin/env bash
set -euo pipefail

# Canonical macOS Developer ID code-signing helper for Sinter.
# Always signs with a stable bundle identifier (`dev.showerthoughts.sinter`) and
# hardened runtime + Apple timestamp so macOS TCC (Removable Volumes, etc.)
# stays permanently valid across rebuilds and releases — never ad-hoc.
#
# Usage:
#   ./scripts/sign-sinter.sh /path/to/sinter
#   ./scripts/sign-sinter.sh /path/to/Sinter.app

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <binary-or-app-path>" >&2
  exit 1
fi

TARGET_PATH="$1"
if [[ ! -e "$TARGET_PATH" ]]; then
  echo "error: signing target not found: $TARGET_PATH" >&2
  exit 1
fi

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "[sign-sinter] Non-macOS host ($(uname -s)); skipping macOS codesign."
  exit 0
fi

IDENTIFIER="${SINTER_SIGN_IDENTIFIER:-dev.showerthoughts.sinter}"
IDENTITY="${SINTER_SIGN_IDENTITY:-}"
KEYCHAIN_ARGS=()

find_identity_hash() {
  local pattern="$1"
  shift
  security find-identity -v -p codesigning "$@" 2>/dev/null \
    | awk -v pat="$pattern" '$0 ~ pat {print $2; exit}'
}

if [[ -z "$IDENTITY" ]]; then
  LOGIN_KC="${HOME}/Library/Keychains/login.keychain-db"
  if [[ -f "$LOGIN_KC" ]]; then
    IDENTITY="$(find_identity_hash 'Developer ID Application: Attribute LLC' "$LOGIN_KC" || true)"
    if [[ -z "$IDENTITY" ]]; then
      IDENTITY="$(find_identity_hash 'Developer ID Application:' "$LOGIN_KC" || true)"
    fi
    if [[ -n "$IDENTITY" ]]; then
      KEYCHAIN_ARGS=(--keychain "$LOGIN_KC")
    fi
  fi
fi

if [[ -z "$IDENTITY" ]]; then
  IDENTITY="$(find_identity_hash 'Developer ID Application: Attribute LLC' || true)"
fi
if [[ -z "$IDENTITY" ]]; then
  IDENTITY="$(find_identity_hash 'Developer ID Application:' || true)"
fi

if [[ -z "$IDENTITY" ]]; then
  echo "error: no 'Developer ID Application' signing identity found in keychain." >&2
  echo "Refusing to fall back to ad-hoc signing (set SINTER_SIGN_IDENTITY to override)." >&2
  exit 1
fi

sign_one() {
  local path="$1"
  codesign \
    --force \
    "${KEYCHAIN_ARGS[@]}" \
    --sign "$IDENTITY" \
    --identifier "$IDENTIFIER" \
    --options runtime \
    --timestamp \
    "$path"
}

echo "[sign-sinter] Signing $TARGET_PATH with '$IDENTITY' (id=$IDENTIFIER)..."
if [[ -d "$TARGET_PATH" && "$TARGET_PATH" == *.app ]]; then
  INNER_BIN="$TARGET_PATH/Contents/MacOS/sinter"
  if [[ -f "$INNER_BIN" ]]; then
    sign_one "$INNER_BIN"
  fi
  sign_one "$TARGET_PATH"
  codesign --verify --deep --strict --verbose=2 "$TARGET_PATH"
else
  sign_one "$TARGET_PATH"
  codesign --verify --strict --verbose=2 "$TARGET_PATH"
fi

echo "[sign-sinter] Verified strict Developer ID signature on $TARGET_PATH."
