# SIN v0.4.0 — FORGE · source build and release checks

Build in a fresh, trusted checkout on **Linux x86-64, Zen 5, Strix Halo
(gfx1151)**, as an ordinary user. No system installation is needed by SIN.
The setup script builds in place; it doesn't install packages, fetch models,
change services, run inference or probe HIP at runtime. Use a simple path
without spaces and a trusted shell environment (including PATH and compiler
flags). Don't reuse someone else's `.venv`, `tools`, `build` or `runtime/lib`.

## 1. Verify inputs

* Match the source revision (`git rev-parse HEAD`) against the full commit ID
  from a trusted release announcement. Check `git status --short` before
  preparing dependencies. For signed tags, verify with `git verify-tag TAG`
  against a previously trusted signer. A tag name alone isn't authentication.
* For an archive, verify the publisher's authenticated checksum list in the
  download directory **before** extraction: `sha256sum -c SHA256SUMS`.
  Reject missing or mismatched entries; checksums from an untrusted source
  don't establish provenance. These are verification instructions, not a
  claim that a signed tag or binary release exists.
* Provide GNU Make, Bash, coreutils, GCC and Clang with C23 and `znver5`,
  ROCm 7.2 with `hipcc` on PATH and accessible KFD/DRM devices. Reference
  toolchain: GCC 16, Clang 23, ROCm 7.2.4, CPython 3.14.9. Python 3.11+
  with `venv` and a matching `regex` wheel is required for Qwen. Use the
  exact version in `requirements.txt`. Don't substitute an arbitrary wheel
  if your platform isn't covered.

## 2. Provision explicitly, then build

From the repository root, prepare the local environment yourself. If it's
already provisioned, skip this block. Set `WHEELS` to a directory containing
only the matching wheel, independently checked against a trusted SHA-256.
The pin identifies a version, **not** a wheel digest.

```sh
python3 -m venv .venv
.venv/bin/python -m pip --isolated --disable-pip-version-check install \
  --no-index --find-links "${WHEELS:?set WHEELS to a verified wheel directory}" \
  --only-binary=:all: --no-deps -r requirements.txt
```

**FORGE (recommended):** `./scripts/setup.sh doctor forge` then `./scripts/setup.sh forge` builds the short-context GPU decoders in one step. Requires G++ with C++17. Start with [the compiler and chat guide](forge.md). No model compilation or discovery happens during setup.

**Conventional GPU only:**

```sh
./scripts/setup.sh doctor gpu
./scripts/setup.sh gpu
./sin --version
```

`doctor` defaults to `gpu`. It checks device permissions and kernel topology
via sysfs, compiler flags, command availability and venv metadata. It doesn't
check ROCm compatibility, wave size or which GPU HIP will select. If KFD
metadata isn't visible (including in a container), check host support and
device access before proceeding. No driver overrides or permission changes
are made. `gpu` repeats preflight and runs `make -j4 gpu` for
`runtime/lib/libsin.so`; `./sin qwen` uses this library without Blood or FTLC.
`./sin --version` checks only the launcher.

**Hybrid models:** `make four`, `make pipeline`, and `make pipeline27` build the Qwen4, Qwen3.6 and dense Qwen3.8 decoders respectively. Choose only the targets you need. The optional `make pipeline27-twin` builds a separate 27B library for `--twin`. Rebuild in a fresh directory: internal memory layouts are not a stable ABI. See [draft recall checks](recall.md#verification) for real-model tests.

**Full (optional):** adds the Blood CLI, FTLC worker, scheduler and CPU lookup
checks. This is not a build of every research target. Review the two upstream
release URLs, licenses and SHA-256 pins in `scripts/toolchain.sh` first.
Only if you trust those releases, explicitly fetch Blood 0.0.25 and FTLC
0.4.28 using curl, GNU tar and gzip. The bootstrap refuses an existing
`tools/` and checks both files before extraction. Keep `tools/blood.tgz`:
full preflight uses GNU diff and a fresh verified extraction to check the
local tree, not PATH copies. To work offline, transfer the intact verified
`tools/` from a trusted staging checkout and skip the first command.

```sh
./scripts/toolchain.sh             # explicit network step, optional full only
./scripts/setup.sh doctor full
./scripts/setup.sh full
```

All modes reject `local.mk` because Make evaluates it as code. For a
reviewed developer override only, put `--allow-local-mk` **before** the
command, e.g. `./scripts/setup.sh --allow-local-mk doctor gpu`. Don't use
this for release verification. Start fresh after changing toolchains;
Make doesn't track every flag or compiler change. Keep durable work out of
`build/` (`make clean` removes it). Reproducing the steps isn't a guarantee
of byte-identical native binaries.

## 3. Verify the candidate

1. **CPU gate, no ROCm, weights or Python packages:** from clean sources with
   Python 3.11+, GNU Make and a C++17 compiler (`g++`), run
   `make check-cpu hybrid-test`. CI also checks shell syntax, invalid setup
   arguments and rejection of corrupted tool inputs. This does not certify HIP.
2. **Hardware gate:** after GPU setup, supply the trusted local Qwen3-0.6B
   Q4_0 GGUF as `SMALL`, verify its digest and run:

   ```sh
   sha256sum "${SMALL:?set SMALL to the verified GGUF path}"
   ./sin qwen "$SMALL" 'The capital of France is' -n 16 --ctx 512
   make check-hybrid
   ```

   Confirm real generation and the HIP differential check. First use may
   calibrate and write local profiles. Never distribute the weights.
3. **Full gate:** after full setup run `make test` and
   `make qwen-test QWEN="$SMALL"`. These exercise native ABI, mapped HIP,
   compiler and model paths; they are **not** CPU-only checks. Record skipped
   gates as unverified, not passing.
4. Record commit, reported version, toolchain versions, device, wheel/model
   hashes, commands and outcomes. Check the release diff and archive contents:
   preserve `LICENSE` and notices; exclude local overrides, models, caches,
   private paths, credentials, downloaded tools and build outputs. Generate
   `sha256sum ARCHIVE > SHA256SUMS` on the final source artifact and distribute
   hashes via an authenticated channel. Recheck a fresh extraction before
   publishing. Do not present experimental measurements as release guarantees.
