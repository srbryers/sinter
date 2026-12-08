#!/bin/sh
set -eu

REPO="srbryers/sinter"
VERSION="${SINTER_VERSION:-v0.30.0}"
INSTALL_DIR="${SINTER_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"

if [ "$OS" != "Darwin" ] || [ "$ARCH" != "arm64" ]; then
  echo "error: sinter prebuilt binaries require Apple Silicon macOS (Darwin arm64); detected $OS $ARCH." >&2
  exit 1
fi

ARCHIVE="sinter-${VERSION}-aarch64-apple-darwin.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading sinter ${VERSION} (Apple Silicon arm64)..."
curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMP_DIR}/${ARCHIVE}"
if curl -fsSL "${BASE_URL}/SHA256SUMS" -o "${TMP_DIR}/SHA256SUMS" 2>/dev/null; then
  echo "Verifying SHA-256 checksum against SHA256SUMS..."
  (cd "$TMP_DIR" && shasum -a 256 -c SHA256SUMS --ignore-missing)
else
  curl -fsSL "${BASE_URL}/${ARCHIVE}.sha256" -o "${TMP_DIR}/${ARCHIVE}.sha256"
  echo "Verifying SHA-256 checksum..."
  (cd "$TMP_DIR" && shasum -a 256 -c "${ARCHIVE}.sha256")
fi

tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "$TMP_DIR"
mkdir -p "$INSTALL_DIR"
install -m 755 "${TMP_DIR}/sinter" "${INSTALL_DIR}/sinter"

# Ensure local ad-hoc signature is valid on Apple Silicon
if command -v codesign >/dev/null 2>&1; then
  codesign --force --sign - "${INSTALL_DIR}/sinter" >/dev/null 2>&1 || true
fi

echo ""
echo "Installed sinter to ${INSTALL_DIR}/sinter"

case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Add ${INSTALL_DIR} to your PATH:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac

echo ""
echo "Quick start (Qwen4-35B-A3B with 484 MB auto-extracted MTP head):"
echo "  sinter serve mlx-community/Qwen4-35B-A3B-4bit-text --mtp mlx-community/Qwen4-35B-A3B-oQ4e-mtp --port 8089"
