#!/usr/bin/env bash
# Canonical Browser WASM build script for Rustata.
#
# Builds `crates/rustata-wasm` for `wasm32-unknown-unknown` with `+simd128`, runs
# `wasm-bindgen --target web` and `wasm-opt -O3 --enable-simd`, measures raw/gzip/brotli sizes,
# and emits `wasm-build-meta.json` so the website's deployment can refuse a stale build.
#
# Usage:
#   scripts/build-wasm.sh [--out-dir <dir>] [--skip-opt]
#
# Defaults:
#   --out-dir ui/public/wasm
set -euo pipefail

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$REPO_ROOT/ui/public/wasm"
SKIP_OPT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --skip-opt)
      SKIP_OPT=1
      shift
      ;;
    -h|--help)
      sed -n '2,14p' "$0"
      exit 0
      ;;
    *)
      echo "build-wasm.sh: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

command -v cargo >/dev/null 2>&1 || { echo "build-wasm.sh: cargo not found" >&2; exit 1; }
command -v wasm-bindgen >/dev/null 2>&1 || {
  echo "build-wasm.sh: wasm-bindgen not found on PATH (~/.local/bin or ~/.cargo/bin)" >&2
  exit 1
}
if [[ "$SKIP_OPT" -eq 0 ]]; then
  command -v wasm-opt >/dev/null 2>&1 || {
    echo "build-wasm.sh: wasm-opt (binaryen) not found on PATH" >&2
    exit 1
  }
fi

MANIFEST="$REPO_ROOT/crates/rustata-wasm/Cargo.toml"
WASM_TARGET_DIR="$REPO_ROOT/crates/rustata-wasm/target"
RAW_WASM="$WASM_TARGET_DIR/wasm32-unknown-unknown/release/rustata_wasm.wasm"

# A browser compiles each function twice: at the first call in a hurry, and later, in the background, for
# speed. Until the second form of the *whole* function is ready, the loops in it run slowly, and a loop
# that is running cannot change over. So functions must stay small: with the usual limits for inlining
# the function that runs commands grew to 400 KB, and the first `regress` took twice as long. These
# options keep the loops in functions of their own (the usual limits are 250 and 325) and do not repeat
# their bodies. They change the time and the size, never a result.
SMALL_FUNCTIONS='-C llvm-args=-inline-threshold=50 -C llvm-args=-inlinehint-threshold=100'
SMALL_FUNCTIONS+=' -C llvm-args=-unroll-threshold=100 -C llvm-args=-unroll-runtime=false'
SMALL_FUNCTIONS+=' -C llvm-args=-unroll-allow-partial=false'

echo "build-wasm: compiling crates/rustata-wasm (wasm32-unknown-unknown +simd128, release)..."
CARGO_TARGET_DIR="$WASM_TARGET_DIR" \
RUSTFLAGS='--cfg getrandom_backend="wasm_js" -C target-feature=+simd128 '"$SMALL_FUNCTIONS" \
  cargo build \
    --manifest-path "$MANIFEST" \
    --target wasm32-unknown-unknown \
    --release \
    --locked

mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR"/rustata_wasm* "$OUT_DIR"/wasm-build-meta.json

echo "build-wasm: running wasm-bindgen --target web -> $OUT_DIR..."
wasm-bindgen \
  --target web \
  --out-dir "$OUT_DIR" \
  --out-name rustata_wasm \
  "$RAW_WASM"

BG_WASM="$OUT_DIR/rustata_wasm_bg.wasm"
PRE_OPT_BYTES="$(wc -c < "$BG_WASM" | tr -d ' ')"

if [[ "$SKIP_OPT" -eq 0 ]]; then
  echo "build-wasm: running wasm-opt -O3 --enable-simd..."
  TMP_OPT="$BG_WASM.opt.wasm"
  # Without the limit, wasm-opt folds every function with a single caller into that caller, however large
  # both are, and undoes SMALL_FUNCTIONS.
  wasm-opt \
    -O3 \
    --one-caller-inline-max-function-size=300 \
    --enable-simd \
    --enable-bulk-memory \
    --enable-nontrapping-float-to-int \
    --enable-sign-ext \
    --enable-mutable-globals \
    --enable-reference-types \
    --strip-debug \
    "$BG_WASM" \
    -o "$TMP_OPT"
  mv "$TMP_OPT" "$BG_WASM"
fi

POST_OPT_BYTES="$(wc -c < "$BG_WASM" | tr -d ' ')"
GZIP_BYTES="$(gzip -9 -c "$BG_WASM" | wc -c | tr -d ' ')"
BROTLI_BYTES="$(node -e '
  const fs = require("fs");
  const zlib = require("zlib");
  const data = fs.readFileSync(process.argv[1]);
  const out = zlib.brotliCompressSync(data, {
    params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 11 },
  });
  process.stdout.write(String(out.length));
' "$BG_WASM")"

JS_BYTES="$(wc -c < "$OUT_DIR/rustata_wasm.js" | tr -d ' ')"
WASM_SHA256="$(sha256sum "$BG_WASM" | awk '{print $1}')"
GIT_HEAD="$(git -C "$REPO_ROOT" rev-parse HEAD)"
GIT_DIRTY="$(git -C "$REPO_ROOT" status --porcelain -- Cargo.toml Cargo.lock crates/rustata-kernel crates/rustata-mata crates/rustata-protocol crates/rustata-wasm | wc -l | tr -d ' ')"
ENGINE_SOURCE_DIGEST="$(python3 - "$REPO_ROOT" <<'PY'
import hashlib, os, sys

root = sys.argv[1]
paths = []
for top in ("Cargo.toml", "Cargo.lock"):
    p = os.path.join(root, top)
    if os.path.isfile(p):
        paths.append((top, p))
for crate in ("crates/rustata-mata", "crates/rustata-kernel", "crates/rustata-protocol", "crates/rustata-wasm"):
    base = os.path.join(root, crate)
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d != "target")
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            paths.append((rel, full))
paths.sort(key=lambda x: x[0])
h = hashlib.sha256()
for rel, full in paths:
    h.update(rel.encode("utf-8"))
    h.update(b"\0")
    with open(full, "rb") as f:
        data = f.read()
    h.update(str(len(data)).encode("ascii"))
    h.update(b"\0")
    h.update(data)
    h.update(b"\0")
print(h.hexdigest())
PY
)"
BUILT_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
WASM_BINDGEN_VER="$(wasm-bindgen --version | awk '{print $2}')"
WASM_OPT_VER="$(if [[ "$SKIP_OPT" -eq 0 ]]; then wasm-opt --version | awk '{print $3}'; else echo skipped; fi)"

cat > "$OUT_DIR/wasm-build-meta.json" <<JSON
{
  "git_sha": "$GIT_HEAD",
  "dirty_engine_files": $GIT_DIRTY,
  "engine_source_digest": "$ENGINE_SOURCE_DIGEST",
  "built_at_utc": "$BUILT_AT",
  "target": "wasm32-unknown-unknown",
  "target_features": ["simd128"],
  "wasm_bindgen_version": "$WASM_BINDGEN_VER",
  "wasm_opt_version": "$WASM_OPT_VER",
  "wasm_file": "rustata_wasm_bg.wasm",
  "wasm_sha256": "$WASM_SHA256",
  "pre_opt_bytes": $PRE_OPT_BYTES,
  "raw_bytes": $POST_OPT_BYTES,
  "gzip_bytes": $GZIP_BYTES,
  "brotli_bytes": $BROTLI_BYTES,
  "js_glue_bytes": $JS_BYTES
}
JSON

echo "build-wasm: done -> $OUT_DIR"
python3 - "$OUT_DIR/wasm-build-meta.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
mb = lambda b: f"{b / (1024*1024):.2f} MiB ({b:,} B)"
print(f"  git_sha   : {m['git_sha']} (dirty_engine_files={m['dirty_engine_files']})")
print(f"  pre-opt   : {mb(m['pre_opt_bytes'])}")
print(f"  raw .wasm : {mb(m['raw_bytes'])}")
print(f"  gzip -9   : {mb(m['gzip_bytes'])}")
print(f"  brotli 11 : {mb(m['brotli_bytes'])}")
print(f"  js glue   : {m['js_glue_bytes']:,} B")
print(f"  sha256    : {m['wasm_sha256']}")
PY
