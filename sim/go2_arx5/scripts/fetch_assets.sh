#!/usr/bin/env bash
# Fetch the pinned UMI-on-Legs Go2+ARX5 URDF and its meshes.
# Uses git partial-clone/sparse-checkout only (no GitHub REST API), then verifies
# the URDF SHA-256 against assets.lock.json.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK="$HERE/assets.lock.json"
SRC_ROOT="$HERE/assets/source"
REPO_DIR="$SRC_ROOT/umi-on-legs"
REPO_URL="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"]["repo"])' "$LOCK")"
COMMIT="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"]["commit"])' "$LOCK")"
EXPECTED_URDF_SHA="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["urdf"]["sha256"])' "$LOCK")"
UPSTREAM_REL="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["urdf"]["upstream_path"])' "$LOCK")"

mkdir -p "$SRC_ROOT"

if [[ ! -d "$REPO_DIR/.git" ]]; then
  rm -rf "$REPO_DIR"
  mkdir -p "$REPO_DIR"
  git -C "$REPO_DIR" init -q
  git -C "$REPO_DIR" remote add origin "$REPO_URL"
  git -C "$REPO_DIR" sparse-checkout init --cone
  git -C "$REPO_DIR" sparse-checkout set mani-centric-wbc/resources/robots
fi

git -C "$REPO_DIR" remote set-url origin "$REPO_URL" 2>/dev/null || \
  git -C "$REPO_DIR" remote add origin "$REPO_URL"
git -C "$REPO_DIR" sparse-checkout set mani-centric-wbc/resources/robots

fetch_ok=0
if git -C "$REPO_DIR" fetch -q --depth 1 --filter=blob:none origin "$COMMIT"; then
  fetch_ok=1
fi

if [[ "$fetch_ok" -eq 0 ]]; then
  echo "Direct fetch by SHA was refused; retrying with a blobless clone..." >&2
  rm -rf "$REPO_DIR"
  git clone -q --filter=blob:none --no-checkout "$REPO_URL" "$REPO_DIR"
  git -C "$REPO_DIR" sparse-checkout init --cone
  git -C "$REPO_DIR" sparse-checkout set mani-centric-wbc/resources/robots
  git -C "$REPO_DIR" fetch -q --depth 1 origin "$COMMIT" || true
fi

git -C "$REPO_DIR" checkout -q --detach "$COMMIT"

URDF_PATH="$REPO_DIR/$UPSTREAM_REL"
if [[ ! -f "$URDF_PATH" ]]; then
  echo "ERROR: URDF not found after checkout: $URDF_PATH" >&2
  exit 1
fi

actual_sha="$(sha256sum "$URDF_PATH" | awk '{print $1}')"
if [[ "$actual_sha" != "$EXPECTED_URDF_SHA" ]]; then
  echo "ERROR: URDF SHA-256 mismatch" >&2
  echo "  expected: $EXPECTED_URDF_SHA" >&2
  echo "  actual:   $actual_sha" >&2
  exit 1
fi

echo "Fetched umi-on-legs @ $COMMIT"
echo "URDF OK: $URDF_PATH"
echo "Next: python3 scripts/prepare_assets.py"
