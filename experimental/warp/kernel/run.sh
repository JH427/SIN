#!/usr/bin/env bash
# Run from the SIN root on an idle device. Emit a receipt only on success.
set -euo pipefail
cd experimental/warp/kernel
umask 077
tmp=$(mktemp -d ./trial.XXXXXXXX)
trap 'rm -f "$tmp/bin" "$tmp/receipt"; rmdir "$tmp"' EXIT
hipcc -std=c++20 -O3 --offload-arch=gfx1151 search.hip -o "$tmp/bin"
"$tmp/bin" > "$tmp/receipt"
cat "$tmp/receipt"
