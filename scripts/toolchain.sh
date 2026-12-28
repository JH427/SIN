#!/bin/sh
# Explicit bootstrap only. --verify is offline and never executes either tool.
set -eu
unset TAR_OPTIONS
CDPATH='' cd "$(dirname "$0")/.."
case "$#:${1-}" in
    0:)
        if [ "$(id -u)" = 0 ]; then
            echo 'Use an unprivileged account.' >&2
            exit 1
        fi
        if [ -e tools ] || [ -L tools ]; then
            echo 'Refusing to overwrite tools/. Use a fresh checkout.' >&2
            exit 1
        fi ;;
    1:--verify) ;;
    *) echo 'usage: scripts/toolchain.sh [--verify]' >&2; exit 2 ;;
esac
stage=$(mktemp -d ./.sin-tools.XXXXXX)
trap 'rm -rf "$stage"' EXIT
if [ "$#" = 0 ]; then
    fetch() {
        curl -q --proto '=https' --proto-redir '=https' -fsSL "$1" -o "$stage/$2"
    }
    fetch https://github.com/rysana-os/ftlc/releases/download/0.4.28/ftlc-x64-linux ftlc
    fetch https://github.com/anomalyco/blood/releases/download/v0.0.25/blood-0.0.25-linux-x86_64.tar.gz blood.tgz
else
    test ! -L tools && test -d tools || exit 1
    cp tools/ftlc tools/blood.tgz "$stage/"
fi
(
    cd "$stage"
    sha256sum -c <<'CHECKS'
aa745a5c199ed656c109e4dc41fb6d251168a2a8b29cbc4eab0aae382271665c  ftlc
0c5e90877eda2a174500dbe02f37b35b0c5e771a7e60919b3eb42cb517fd7e84  blood.tgz
CHECKS
    tar xzf blood.tgz
    chmod +x ftlc
    test -x blood
)
if [ "$#" = 0 ]; then
    mv -T "$stage" tools
else
    diff -qr --no-dereference "$stage" tools
    test -x tools/blood && test -x tools/ftlc
fi
