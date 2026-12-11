# typhoon Low-Token Engineering Workflow

Designed to build `typhoon` cleanly within a token-constrained Pro subscription.

## Per-Session Protocol
1. **Start fresh per micro-milestone:** Open a new chat for each deliverable and begin with *"Continue from `STATUS.md`"*.
2. **Minimal context loading:** Read only `STATUS.md`, the single relevant `docs/specs/*.md` file, and the target source/test files. Do not re-read the full upstream design document during coding sessions.
3. **Use `/compact`** if a debugging session runs long rather than carrying huge history.
4. **Targeted, terse test runs:** Run `./scripts/typhoon test-one test/unit/<file>.jl` during development. Run `./scripts/typhoon test-unit` and `./scripts/typhoon test-cred` before closing a milestone.
5. **Deterministic gates over agentic reviews:** Every physics or geometry addition is verified by unit tests (`test/unit/`) and quantitative credibility tests (`test/credibility/`), not multi-agent review loops.
6. **End of session:** Update `STATUS.md` (keep under ~45 lines) with newly locked invariant numbers and the exact next task, then commit cleanly.

## On-Device GPU Discipline (From Day 1)
- Every compute kernel is written with `KernelAbstractions.@kernel` and tested on **both** `CPU()` and `CUDABackend()`.
- Zero heap allocations (`Vector`, `Dict`, `push!`) inside `@kernel` functions; use `StaticArrays` (`SVector`, `MVector`) or fixed-capacity stack/device scratch buffers.
- Keep data in Structure-of-Arrays (SoA) device arrays; never scalar-index device arrays on the host outside tests/debugging (`CUDA.allowscalar(false)`).
- Maintain exact `Float64` precision for all geometry metrics, swept volumes, and conservative/primitive states to preserve $< 10^{-13}$ GCL and free-stream invariants.

## Code Conventions (from `AGENTS.md`)
- Always refer to the solver in lowercase: `typhoon`.
- Prefer descriptive function and variable names over inline comments.
- Write thorough docstrings on all large/exported functions.
- Keep all MPI orchestration strictly in Julia (`MPI.jl`); never cross MPI across FFI if a C++/Kokkos shim is added later.

## Native Build (host modules, no container)
When a container engine is unavailable (for example, no writable podman storage root), the same stack can come from host modules. Kokkos is vendored as the `ext/kokkos` git submodule (pinned to `4.5.01`).

Provide a host environment script, kept out of the repository (`scripts/env/` is git-ignored), at `scripts/env/native_env.sh` or anywhere pointed to by `TYPHOON_NATIVE_ENV`. It must:
- load a C++17 compiler, CUDA, CUDA-aware OpenMPI, parallel HDF5, Julia 1.11 and CMake ≥ 3.22 (tested: gcc 12.3.0, CUDA 12.8.0, OpenMPI 4.1.6, HDF5 1.14.6, Julia 1.11.2, CMake 3.31.6);
- export `KOKKOS_ROOT` (suggested `.local/kokkos`), `TYPHOON_LOCAL_PREFIX` (suggested `.local`), `TYPHOON_KOKKOS_ARCH` (e.g. `HOPPER90`, `ADA89`) and `JULIA_DEPOT_PATH` (suggested `.local/julia-depot`);
- export `TYPHOON_SYSTEM_MPI_LIB`, `TYPHOON_SYSTEM_HDF5_LIB` and `TYPHOON_SYSTEM_HDF5_HL_LIB` (absolute paths of `libmpi.so`, `libhdf5.so` and `libhdf5_hl.so`) for `make bootstrap`;
- prepend `${KOKKOS_ROOT}/bin` to `PATH` and `${KOKKOS_ROOT}/lib64` to `LD_LIBRARY_PATH`.

```bash
git submodule update --init ext/kokkos
export TYPHOON_RUNTIME=native            # all ./scripts/typhoon / make targets run on the host
make build-kokkos                        # builds Kokkos (CUDA + OpenMP + Serial) into $KOKKOS_ROOT, then libtyphoon_kokkos.so
make bootstrap                           # Julia depot with system OpenMPI + parallel HDF5 preferences
make check-env && make test-unit && make test-cred
```

- Source the environment script for interactive work.
- Delete `$KOKKOS_ROOT` to force a Kokkos rebuild (for example after changing `TYPHOON_KOKKOS_ARCH`).
- CUDA.jl warns when Julia is not an official binary build; this has been cosmetic so far, and an official Julia 1.11 tarball is the fallback if CUDA.jl misbehaves.
