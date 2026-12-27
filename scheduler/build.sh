#!/bin/sh
set -eu
cd "$(dirname "$0")"

blood=${BLOOD:-blood}
ftlc=${FTLC:-ftlc}
out=../build/scheduler
mkdir -p "$out"
export TMPDIR=$(realpath "$out")
"$blood" check
"$blood" test --engine native
"$blood" lint
"$blood" build --release -o "$out/policy"
"$ftlc" -std=c23 -O3 worker.c -o "$out/lookup"
