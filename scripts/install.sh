#!/bin/sh
set -eu

REPO="srbryers/sinter"
VERSION="${SINTER_VERSION:-v0.37.0}"
INSTALL_DIR="${SINTER_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "${OS}:${ARCH}" in
  Darwin:arm64)
    TARGET="aarch64-apple-darwin"
    LABEL="Apple Silicon arm64 (Metal)"
    ;;
  Linux:x86_64)
    TARGET="x86_64-unknown-linux-gnu"
    LABEL="Linux x86_64 (NVIDIA CUDA)"
    ;;
  *)
    echo "error: prebuilt sinter binaries support macOS Apple Silicon (Darwin arm64) and Linux x86_64 (CUDA); detected $OS $ARCH." >&2
    exit 1
    ;;
esac

ARCHIVE="sinter-${VERSION}-${TARGET}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

verify_checksum() {
  MANIFEST="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    (cd "$TMP_DIR" && sha256sum -c "$MANIFEST" --ignore-missing)
  else
    (cd "$TMP_DIR" && shasum -a 256 -c "$MANIFEST" --ignore-missing)
  fi
}

echo "Downloading sinter ${VERSION} (${LABEL})..."
curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMP_DIR}/${ARCHIVE}"
if curl -fsSL "${BASE_URL}/SHA256SUMS" -o "${TMP_DIR}/SHA256SUMS" 2>/dev/null; then
  echo "Verifying SHA-256 checksum against SHA256SUMS..."
  verify_checksum "SHA256SUMS"
else
  curl -fsSL "${BASE_URL}/${ARCHIVE}.sha256" -o "${TMP_DIR}/${ARCHIVE}.sha256"
  echo "Verifying SHA-256 checksum..."
  verify_checksum "${ARCHIVE}.sha256"
fi

tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "$TMP_DIR"
mkdir -p "$INSTALL_DIR"
install -m 755 "${TMP_DIR}/sinter" "${INSTALL_DIR}/sinter"

# Preserve real Developer ID signatures on Apple Silicon; never overwrite a valid signature with ad-hoc.
if [ "$OS" = "Darwin" ] && command -v codesign >/dev/null 2>&1; then
  if ! codesign --verify --strict "${INSTALL_DIR}/sinter" >/dev/null 2>&1; then
    echo "warning: downloaded sinter binary had no valid macOS signature; applying local ad-hoc signature" >&2
    codesign --force --sign - "${INSTALL_DIR}/sinter" >/dev/null 2>&1 || true
  fi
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
echo "Quick start (Qwen4-35B-A3B with Adaptive DFlash2 speculative decoding):"
echo "  sinter serve mlx-community/Qwen4-35B-A3B-4bit-text --dflash RadixArk/Qwen4-35B-A3B-Dflash2 --port 8089"
