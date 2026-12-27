#!/bin/sh
# Optional, user-invoked toolchain bootstrap. Never runs during make.
set -eu
cd "$(dirname "$0")/.."
mkdir -p tools
stage=$(mktemp -d tools/.fetch.XXXXXX)
trap 'rm -rf "$stage"' EXIT
curl --proto '=https' --proto-redir '=https' -fsSL https://github.com/rysana-os/ftlc/releases/download/0.4.28/ftlc-x64-linux -o "$stage/ftlc"
curl --proto '=https' --proto-redir '=https' -fsSL https://github.com/anomalyco/blood/releases/download/v0.0.25/blood-0.0.25-linux-x86_64.tar.gz -o "$stage/blood.tgz"
(cd "$stage" && sha256sum -c <<'CHECKS'
aa745a5c199ed656c109e4dc41fb6d251168a2a8b29cbc4eab0aae382271665c  ftlc
0c5e90877eda2a174500dbe02f37b35b0c5e771a7e60919b3eb42cb517fd7e84  blood.tgz
CHECKS
 tar xzf blood.tgz && rm blood.tgz && chmod +x ftlc)
cp -a "$stage"/. tools/
