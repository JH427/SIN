#!/usr/bin/env bash
# Optional user-level launcher. Never modifies PATH or replaces an existing file.
set -euo pipefail
if (( EUID == 0 || $# )); then echo 'Usage: ./scripts/install-user.sh (unprivileged)' >&2; exit 2; fi
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
[[ -x $root/sin && -x $root/.venv/bin/python ]] || { echo 'Provision SIN first.' >&2; exit 1; }
umask 077
bin=$HOME/.local/bin
mkdir -p -- "$bin"
if command -v sin >/dev/null || [[ -e $bin/sin || -L $bin/sin ]]; then
    echo 'sin already exists. Nothing changed.' >&2; exit 1
fi
tmp=$(mktemp "$bin/.sin.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
printf '#!/usr/bin/env bash\nexec %q "$@"\n' "$root/sin" >"$tmp"
chmod 700 "$tmp"
ln -T -- "$tmp" "$bin/sin"
printf 'Created %s/sin. Keep the checkout in place.\n' "$bin"
if ! command -v sin >/dev/null; then echo 'Add ~/.local/bin to PATH to use sin outside the checkout.'; fi
