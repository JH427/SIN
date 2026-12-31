#!/usr/bin/env bash
# Same offline setup guardrails locally and on GitHub. Never run downloaded tools.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
bash -n scripts/setup.sh
bash -n scripts/install-user.sh
sh -n scripts/toolchain.sh
sh -n sin
./scripts/setup.sh --help
status=0
./scripts/setup.sh unknown || status=$?
test "$status" = 2
fixture=$(mktemp -d)
trap 'rm -rf -- "$fixture"' EXIT
mkdir "$fixture/tools"
cp -r scripts "$fixture/"
touch "$fixture/tools/ftlc" "$fixture/tools/blood.tgz"
if "$fixture/scripts/toolchain.sh" --verify >"$fixture/log" 2>&1; then
    echo 'Invalid tools unexpectedly passed verification' >&2
    exit 1
fi
grep -F 'ftlc: FAILED' "$fixture/log"
grep -F 'blood.tgz: FAILED' "$fixture/log"
python3 -B -m experimental.warp.crucible_report --svg "$fixture/chart.svg" > /dev/null
cmp assets/crucible.svg "$fixture/chart.svg"
