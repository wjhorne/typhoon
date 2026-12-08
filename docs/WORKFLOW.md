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
