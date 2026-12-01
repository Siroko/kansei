#!/usr/bin/env bash
# Copy the engine's Rust sources (tracked files under rust/, without other examples' assets) and this
# example to the PC's task folder, or pull a folder back.
#
#   training/pc/sync.sh                      # code -> <base>/code
#   training/pc/sync.sh --pull <remote subdir> <local dir>
#
# NF_HOST and NF_BASE override the PC and its folder.
set -euo pipefail
export COPYFILE_DISABLE=1          # no macOS AppleDouble (._*) files in the archive
HOST=${NF_HOST:-sirok@orion.local}
BASE=${NF_BASE:-C:/Users/sirok/fm/kansei-neural-fluid-example}
HERE=$(cd "$(dirname "$0")/../.." && pwd)          # the example's folder
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=30 -o HostKeyAlias=ssh.felixmartinez.dev -o HostKeyAlgorithms=ssh-ed25519 "$HOST")

if [ "${1:-}" = "--pull" ]; then
  mkdir -p "$3"
  "${SSH[@]}" "tar -C $BASE/$2 -cf - ." | tar -C "$3" -xf -
  exit 0
fi

LIST=$(mktemp)
trap 'rm -f "$LIST"' EXIT
( cd "$REPO" && git ls-files --cached --others --exclude-standard rust \
    | grep -v -E '^rust/kansei-wasm/(examples|demos)/[^/]+/www/assets/' \
    | grep -v -E '^rust/kansei-wasm/examples/neural-fluid/training/(data|runs)/' ) > "$LIST"
"${SSH[@]}" "powershell -NoProfile -Command \"New-Item -ItemType Directory -Force -Path $BASE/code | Out-Null\""
tar -C "$REPO" -cf - -T "$LIST" | "${SSH[@]}" "tar -C $BASE/code -xf -"
echo "synced $(wc -l < "$LIST" | tr -d ' ') files to $HOST:$BASE/code"
