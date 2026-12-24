#!/usr/bin/env bash
# Reproducible build & measurement manifest generator for Sinter Confidential GPU containers.
# Produces a pinned SHA-256 binary/image measurement suitable for Mahi Settings -> Privacy & encryption -> Custom Enclave.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TAG="${1:-sinter-confidential:v$(awk -F'"' '/^version = / {print $2; exit}' "$REPO_ROOT/Cargo.toml")}"
OUT_DIR="${2:-/tmp/sinter-confidential-release}"
SOURCE_DATE_EPOCH="$(git -C "$REPO_ROOT" log -1 --pretty=%ct 2>/dev/null || echo 1766534400)"

mkdir -p "$OUT_DIR"

echo "[sinter-confidential] Building reproducible Linux CUDA enclave image: $TAG (SOURCE_DATE_EPOCH=$SOURCE_DATE_EPOCH)"
docker buildx build \
  --platform linux/amd64 \
  --build-arg "SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH}" \
  --file "$REPO_ROOT/Dockerfile.confidential" \
  --tag "$TAG" \
  --load \
  "$REPO_ROOT"

BINARY_SHA256="$(docker run --rm --entrypoint cat "$TAG" /etc/sinter/sinter.sha256 | awk '{print $1}')"
IMAGE_ID="$(docker image inspect "$TAG" --format '{{.Id}}')"
GIT_SHA="$(git -C "$REPO_ROOT" rev-parse HEAD)"

cat > "$OUT_DIR/measurement-manifest.json" <<EOF
{
  "version": "pq-host-v1",
  "image_tag": "${TAG}",
  "image_id": "${IMAGE_ID}",
  "git_sha": "${GIT_SHA}",
  "source_date_epoch": ${SOURCE_DATE_EPOCH},
  "binary_sha256": "${BINARY_SHA256}",
  "attestation_endpoint": "/v1/attestation",
  "e2ee_endpoint": "/v1/e2ee/chat/completions",
  "kem_suite": "ml-kem-1024+x25519+hkdf-sha512",
  "aead_suite": "aes-256-gcm"
}
EOF

echo "[sinter-confidential] Wrote reproducible measurement manifest to $OUT_DIR/measurement-manifest.json"
cat "$OUT_DIR/measurement-manifest.json"
