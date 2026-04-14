# AGENTS.md

## Cursor Cloud specific instructions

This is a C++ compiler toolchain project (AscendNPU IR / BiShengIR) built on LLVM/MLIR. There are no web services, databases, or Docker containers.

### System dependencies

The following must be installed (not covered by the update script):

- **CMake >= 3.28** (pre-installed in the VM)
- **Ninja >= 1.12.0** — the apt `ninja-build` package (1.11.1) is too old; install 1.12.1 binary from GitHub releases to `/usr/local/bin/ninja`
- **Clang/Clang++ >= 10** (pre-installed as clang-18)
- **g++ / libstdc++-14-dev** — Clang 18 selects GCC 14 headers; `libstdc++-14-dev` must be installed or compilation fails with "iostream not found"
- **libstdc++.so symlink** — create `/usr/lib/x86_64-linux-gnu/libstdc++.so -> /usr/lib/gcc/x86_64-linux-gnu/13/libstdc++.so` or linking fails with "cannot find -lstdc++"
- **ccache** (optional, speeds up rebuilds)
- **lld** (optional, speeds up linking)
- **Python 3 psutil** — required by LLVM LIT test runner for timeout support (`pip3 install psutil`)

### Build and test commands

See `docs/source/en/introduction/quick_start/installing_guide.md` for full details. Key commands:

- **First build (with patches):** `./build-tools/build.sh -o ./build --build-type Release --apply-patches --fast-build -j 3`
- **Incremental build:** `./build-tools/build.sh -o ./build --build-type Release --fast-build -j 3`
- **Rebuild from scratch:** `./build-tools/build.sh -o ./build --build-type Release --fast-build -j 3 -r`
- **Run tests:** `cd build && LIT_OPTS="--timeout=30" cmake --build . --target check-bishengir -j 3`
- **Run single test:** `./build/bin/llvm-lit bishengir/test/<path-to-test>.mlir -sv`
- **Run bishengir-opt:** `./build/bin/bishengir-opt <input.mlir> [passes] [flags]`

### Gotchas

- The initial build from clean takes ~45 minutes on a 4-core VM (5237 compilation steps). Incremental rebuilds for BiShengIR-only changes are fast (seconds to minutes).
- Git submodules must be initialized before building: `git submodule update --init --recursive --depth 1`. The `--depth 1` flag saves significant time/space.
- Patches must be applied on first build via `--apply-patches`. Once applied, subsequent builds do not need this flag.
- Before building, run `ulimit -n 65535` to avoid "too many open files" errors.
- Test results: "Unsupported" tests are expected (e.g., tests requiring Ascend CANN toolkit or NPU hardware). 0 Failed = pass.
- The build produces key binaries in `build/bin/`: `bishengir-opt`, `bishengir-compile`, `bishengir-lsp-server`.
