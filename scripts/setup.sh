#!/usr/bin/env bash
# Build only from a trusted checkout and already-provisioned dependencies.
set -euo pipefail
usage() {
    echo 'Usage: scripts/setup.sh [--allow-local-mk] {doctor [gpu|forge|full]|gpu|forge|full}'
    echo 'Offline. See docs/release.md for prerequisites and verification.'
}
invalid() { usage >&2; exit 2; }
allow_local=no
if [[ ${1-} == --allow-local-mk ]]; then allow_local=yes; shift; fi
case ${1-} in
    -h|--help) usage; exit 0 ;;
    doctor) action=doctor; shift ;;
    gpu|forge|full) action=build ;;
    *) invalid ;;
esac
(( $# <= 1 )) || invalid
mode=${1-gpu}
case $mode in gpu|forge|full) ;; *) invalid ;; esac
unset CDPATH MAKEFLAGS GNUMAKEFLAGS MAKEFILES MFLAGS TAR_OPTIONS
cd -- "$(dirname -- "$0")/.."
failed=0
problem() { echo "FAIL: $*" >&2; failed=1; }
if (( EUID == 0 )); then problem 'Use an unprivileged account.'; exit 1; fi
[[ $(uname -sm) == 'Linux x86_64' ]] || problem 'Expected Linux x86-64.'
[[ $PWD =~ ^[a-zA-Z0-9_./+-]+$ ]] || problem 'Use a simple checkout path without spaces or shell metacharacters.'
if [[ -e local.mk || -L local.mk ]]; then
    if [[ $allow_local != yes ]]; then
        problem 'Make reads local.mk. Use a clean checkout or review it and pass --allow-local-mk.'
    else
        echo 'WARNING: local.mk can execute code and change the build.' >&2
    fi
fi
for tool in make gcc clang hipcc python3; do
    command -v "$tool" >/dev/null || problem "Missing $tool on PATH."
done
for cc in gcc clang; do
    if command -v "$cc" >/dev/null; then
        "$cc" -std=c23 -march=znver5 -Werror -x c -fsyntax-only - </dev/null || problem "$cc needs C23 and znver5 support."
    fi
done
if [[ -x .venv/bin/python ]]; then
    .venv/bin/python -IB - <<'PY' || problem 'Check Python 3.11+ and the pinned .venv dependency.'
import importlib.metadata as metadata
import sys
from pathlib import Path
if sys.version_info < (3, 11) or Path(sys.prefix).resolve() != Path('.venv').resolve():
    sys.exit('Expected a project virtual environment with Python >=3.11')
requirement = Path('requirements.txt').read_text().strip()
try:
    installed = 'regex==' + metadata.version('regex')
except metadata.PackageNotFoundError:
    sys.exit('Missing ' + requirement)
if installed != requirement:
    sys.exit(f'Expected {requirement}, found {installed}')
print(sys.version.split()[0], installed)
PY
else
    problem 'Missing .venv/bin/python; provision the project environment first.'
fi
# Read kernel metadata only. Do not initialize HIP, open a device or launch a kernel.
[[ -r /dev/kfd && -w /dev/kfd ]] || problem 'Need read/write access to /dev/kfd.'
render=no
for node in /dev/dri/renderD*; do
    if [[ -r $node && -w $node ]]; then render=yes; break; fi
done
[[ $render == yes ]] || problem 'No accessible DRM render node.'
grep -qsE '^gfx_target_version[[:space:]]+110501$' /sys/class/kfd/kfd/topology/nodes/*/properties ||
    problem 'KFD topology does not advertise gfx1151 (110501).'
if [[ $mode == forge ]] && ! command -v g++ >/dev/null; then problem 'Need g++ to build hybrid decoders.'; fi
if [[ $mode == full ]]; then
    ./scripts/toolchain.sh --verify || problem 'Need verified tools/ from scripts/toolchain.sh.'
fi
if (( failed )); then echo 'See docs/release.md.' >&2; exit 1; fi
echo "Preflight passed ($mode); HIP runtime not tested."
[[ $action == build ]] || exit 0
if [[ $mode == gpu ]]; then
    make -j4 gpu
elif [[ $mode == forge ]]; then
    make -j4 forge
else
    args=("BLOOD=$PWD/tools/blood" "FTLC=$PWD/tools/ftlc")
    make -j4 "${args[@]}" all
    make "${args[@]}" phase4-scheduler
fi
