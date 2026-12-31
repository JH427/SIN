# Contributing to SIN

A useful first contribution can be a failing ten-line test, a correction to a build step, or a result from a second Strix Halo machine. **You do not need a GPU, a checkpoint or prior approval to submit a small fix.**

## Pick a path

| What you have | Start here | What helps reviewers |
|---|---|---|
| Linux and a C++ compiler | `make check` | A small fixture that fails before the fix and passes after |
| Strix Halo, no model | [Run `make check-halo`](docs/strix-halo.md) | A [hardware report](https://github.com/JH427/SIN/issues/new?template=halo.yml), including failures |
| A supported local model | [Reproduce a comparison](experimental/RESEARCH.md) | Pinned inputs and both timings, plus any output or stop differences |
| A new kernel, model family, API or format idea | [Open a proposal](https://github.com/JH427/SIN/issues/new?template=proposal.yml) | The limiting operation, smallest test and a result that would rule the idea out |

For a vulnerability, use [private reporting](SECURITY.md), not an issue. For a normal bug, [give us a reproduction](https://github.com/JH427/SIN/issues/new?template=bug.yml). Check existing issues before starting a large change.

## First pull request

Fork the repository on GitHub. Use current `main` for development, not the stable tag used in the installation guide. Work in a clean, trusted checkout as an ordinary user. Make reads `local.mk` if present; don't reuse a stranger's build directory.

```sh
git clone https://github.com/YOUR-USERNAME/SIN.git
cd SIN
git remote add upstream https://github.com/JH427/SIN.git
git fetch upstream main
git switch -c fix/describe-the-problem upstream/main
make check
```

The model-free lane uses Linux x86-64, Bash, GNU Make, coreutils, Python 3.11+ and G++ with C++17. No ROCm, Blood, FTLC, Python packages, models or network access are needed by `make check`. For inference builds follow [the release guide](docs/release.md). Do not run tests against a live service or use private requests as fixtures.

**Small starting tasks:** try a malformed SHNF section in `forge/test_format.py`, add an API stop-boundary case under `tests/`, or test a prompt-tile boundary in `hybrid/test_prompt_tiles.py`. Run the focused test first, then the full checks. To explore measurements without a GPU, try `python3 -B -m experimental.warp.crucible_report`.

| Area | Implementation | Check |
|---|---|---|
| C ABI, CPU and HIP kernels | `include/sin.h`, `src/` | `make check` for references; separately build the affected native target |
| GGUF / SHNF compiler | `forge/` | `python3 -B -m unittest forge.test_format forge.test_cli` |
| Hybrid state, rollback, QSA | `hybrid/` | `make hybrid-test wave32-test`; `make check-halo` on device |
| Server and client behavior | `qwen/`, `hybrid/serve.py` | `python3 -B -m unittest discover -s tests -p 'test*api.py'` |
| Blood launcher and FTLC worker | `runtime/`, `scheduler/` | [Optional full build](docs/release.md); not covered by CPU CI |
| WARP experiments | `experimental/warp/` | `python3 -B -m unittest experimental.warp.test_warp` and the relevant lab runner |

## What makes a change reviewable

1. Keep one purpose per PR. Explain the problem, approach, behavior change and tradeoff. Follow local style; avoid repository-wide formatting. Keep generated charts reproducible from reviewed, sanitized measurements.
2. Include a regression test where possible. Give the exact checks you ran and say what you could not run. **CPU CI does not certify GPU execution.** A maintainer can help arrange hardware reproduction.
3. Put unproven performance paths behind a separate build or explicit option. Preserve the reference path. Do not change ABI, persistent layout, launcher behavior, precision or defaults as a side effect. Read the [measurement rules](experimental/RESEARCH.md) before benchmarking. Correct negative results are welcome.
4. You must understand and be able to explain your patch, including generated code. If using an assistant, respect the license and confidentiality of the input, review every line and verify claims yourself. Don't automate issue floods or unsolicited reviews.
5. Discuss the work, not the person. Give specific, respectful feedback. No harassment, personal attacks, disclosure of private information or pressure to publish unverified numbers.

Before submitting, run `make check`, stage only the intended files and inspect `git diff --cached --check` and `git diff --cached`. Don't commit weights, compilers, caches, local profiles, secrets, traces containing prompts, raw machine dumps or absolute personal paths. Push your branch to your fork and open a PR targeting `JH427/SIN:main`.

`main` is protected. Use a pull request even for maintainer changes. Before merge, bring the branch up to date with `main`, resolve review conversations and wait for **Model-free / Python 3.11** and **Model-free / Python 3.14** from GitHub Actions. No fixed approval count is required. Direct updates, force pushes and deletion of `main` are blocked. If a PR changes these job names, coordinate the required checks with a maintainer first.

## Rights and review

By submitting a contribution you confirm you have the right to offer it under [MIT + No Capture 1.1](LICENSE). This is **source-available, not standard MIT or OSI open source**. Preserve applicable notices; link external sources and identify their licenses. Do not paste vendor code, model data or benchmark material you cannot redistribute. A passing check is not automatic approval or a promise of a release.

The [community conduct policy](CODE_OF_CONDUCT.md) applies to issues and reviews.
