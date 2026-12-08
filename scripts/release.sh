#!/usr/bin/env bash
set -euo pipefail

# One-command release pipeline for Sinter (Apple Silicon arm64).
# Usage:
#   ./scripts/release.sh v0.28.0 [--notes-file <path>] [--skip-tests] [--dry-run]

usage() {
  cat <<'EOF'
Usage: ./scripts/release.sh vX.Y.Z [OPTIONS]

Options:
  --notes-file <path>   Markdown file for GitHub Release notes (default: --generate-notes)
  --skip-tests          Skip `cargo test -- --test-threads=1`
  --dry-run             Build, verify, and package locally without pushing or publishing
  -h, --help            Show this help message
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 1
fi

TAG=""
NOTES_FILE=""
SKIP_TESTS=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --notes-file)
      NOTES_FILE="${2:-}"
      shift 2
      ;;
    --skip-tests)
      SKIP_TESTS=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    v*)
      if [[ -n "$TAG" ]]; then
        echo "error: multiple versions specified ('$TAG' and '$1')" >&2
        exit 1
      fi
      TAG="$1"
      shift
      ;;
    *)
      echo "error: unknown argument '$1'" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ ! "$TAG" =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]]; then
  echo "error: version tag must look like vX.Y.Z (got '$TAG')" >&2
  exit 1
fi
VER="${TAG#v}"

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "error: release packaging must run on Apple Silicon macOS (Darwin arm64)" >&2
  exit 1
fi

# 1. Verify version alignment across Cargo.toml and scripts/install.sh
CARGO_VER="$(awk -F'"' '/^version = /{print $2; exit}' Cargo.toml)"
INSTALL_VER="$(sed -n 's/^VERSION="${SINTER_VERSION:-\(v[^}]*\)}"$/\1/p' scripts/install.sh | head -n 1)"

if [[ "$CARGO_VER" != "$VER" ]]; then
  echo "error: Cargo.toml version is '$CARGO_VER' (expected '$VER')" >&2
  exit 1
fi
if [[ "$INSTALL_VER" != "$TAG" ]]; then
  echo "error: scripts/install.sh default version is '$INSTALL_VER' (expected '$TAG')" >&2
  exit 1
fi

# 2. Verify clean git state on main
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [[ "$BRANCH" != "main" && "$DRY_RUN" -eq 0 ]]; then
  echo "error: must release from branch 'main' (currently on '$BRANCH')" >&2
  exit 1
fi
if [[ -n "$(git status --porcelain)" && "$DRY_RUN" -eq 0 ]]; then
  echo "error: working tree is dirty; commit or stash changes before releasing" >&2
  git status --short >&2
  exit 1
fi
if git rev-parse "$TAG" >/dev/null 2>&1 && [[ "$DRY_RUN" -eq 0 ]]; then
  echo "error: git tag '$TAG' already exists" >&2
  exit 1
fi

# 3. Run full test suite (including Metal 4 GPU parity tests)
if [[ "$SKIP_TESTS" -eq 0 ]]; then
  echo "[release] Running full test suite (cargo test -- --test-threads=1)..."
  cargo test -- --test-threads=1
fi

# 4. Build release binary and verify version string
echo "[release] Building release binary..."
cargo build --release
BUILT_VER="$(./target/release/sinter --version | awk '{print $2}')"
if [[ "$BUILT_VER" != "$VER" ]]; then
  echo "error: built binary reports version '$BUILT_VER' (expected '$VER')" >&2
  exit 1
fi

# 5. Package tarball + SHA-256 in /tmp (never inside repo or _artifacts)
STAGE_DIR="/tmp/sinter-release-${TAG}"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"
trap 'rm -rf "$STAGE_DIR"' EXIT

cp ./target/release/sinter "$STAGE_DIR/sinter"
chmod 755 "$STAGE_DIR/sinter"
codesign --force --sign - "$STAGE_DIR/sinter" >/dev/null 2>&1 || true

ARCHIVE="sinter-${TAG}-aarch64-apple-darwin.tar.gz"
(
  cd "$STAGE_DIR"
  tar -czf "$ARCHIVE" sinter
  shasum -a 256 "$ARCHIVE" > "${ARCHIVE}.sha256"
  cp "${ARCHIVE}.sha256" "SHA256SUMS"
)
SHA256="$(awk '{print $1}' "$STAGE_DIR/${ARCHIVE}.sha256")"
echo "[release] Packaged ${ARCHIVE} (sha256: ${SHA256})"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[release] Dry run complete. No git tags, GitHub releases, or tap formulas were modified."
  exit 0
fi

# 6. Tag & push main + public-release + tag
echo "[release] Tagging ${TAG} and pushing main + public-release..."
git branch -f public-release main
git tag -a "$TAG" -m "sinter ${TAG}"
git push origin main public-release "$TAG"

# 7. Publish GitHub Release
echo "[release] Creating GitHub Release ${TAG}..."
if [[ -n "$NOTES_FILE" ]]; then
  gh release create "$TAG" \
    "$STAGE_DIR/$ARCHIVE" \
    "$STAGE_DIR/${ARCHIVE}.sha256" \
    "$STAGE_DIR/SHA256SUMS" \
    --title "sinter ${TAG}" \
    --notes-file "$NOTES_FILE"
else
  gh release create "$TAG" \
    "$STAGE_DIR/$ARCHIVE" \
    "$STAGE_DIR/${ARCHIVE}.sha256" \
    "$STAGE_DIR/SHA256SUMS" \
    --title "sinter ${TAG}" \
    --generate-notes
fi

# 8. Update Homebrew tap srbryers/homebrew-tap Formula/sinter.rb
echo "[release] Updating srbryers/homebrew-tap Formula/sinter.rb..."
FORMULA_CONTENT="$(cat <<EOF
class Sinter < Formula
  desc "Pure Rust and hand-fused Metal 4 (with Metal 3 fallback) LLM inference engine for Apple Silicon"
  homepage "https://github.com/srbryers/sinter"
  version "${VER}"
  license "Apache-2.0"

  depends_on :macos
  depends_on arch: :arm64

  url "https://github.com/srbryers/sinter/releases/download/${TAG}/${ARCHIVE}"
  sha256 "${SHA256}"

  def install
    bin.install "sinter"
  end

  test do
    assert_match "sinter serve", shell_output("#{bin}/sinter --help")
  end
end
EOF
)"
FORMULA_B64="$(printf '%s\n' "$FORMULA_CONTENT" | base64 | tr -d '\n')"
FORMULA_SHA="$(gh api repos/srbryers/homebrew-tap/contents/Formula/sinter.rb --jq '.sha')"
gh api \
  --method PUT \
  repos/srbryers/homebrew-tap/contents/Formula/sinter.rb \
  -f message="sinter ${TAG}" \
  -f content="$FORMULA_B64" \
  -f sha="$FORMULA_SHA" \
  >/dev/null

# 9. Install locally to ~/.local/bin/sinter and restart LaunchAgent if installed
INSTALL_PATH="${HOME}/.local/bin/sinter"
PLIST_PATH="${HOME}/Library/LaunchAgents/com.mahi.sinter-server.plist"
mkdir -p "$(dirname "$INSTALL_PATH")"
if [[ -f "$PLIST_PATH" ]]; then
  echo "[release] Reloading com.mahi.sinter-server with ${TAG}..."
  launchctl unload "$PLIST_PATH" 2>/dev/null || true
  sleep 1
fi
install -m 755 "$STAGE_DIR/sinter" "$INSTALL_PATH"
codesign --force --sign - "$INSTALL_PATH" >/dev/null 2>&1 || true
if [[ -f "$PLIST_PATH" ]]; then
  launchctl load "$PLIST_PATH"
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    if curl -fsS http://127.0.0.1:8089/v1/models >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
  echo "[release] Live :8089 /v1/models:"
  curl -fsS http://127.0.0.1:8089/v1/models | head -c 400
  echo ""
fi

echo "[release] Successfully shipped sinter ${TAG}!"
