# Dissertation fork — SE-bench firmware (PULP RI5CY)

Snapshot of [`pulp-platform/riscv`](https://github.com/pulp-platform/riscv)
(PULP RI5CY) with the Streaming Engine benchmark firmware added, for the MSc
dissertation *Configurable Streaming Engine for RISC-V Systems* (Gonçalo
Pereira, FEUP).

## Why a snapshot

`pulp-platform/riscv` now redirects to
[`openhwgroup/cv32e40p`](https://github.com/openhwgroup/cv32e40p), which has
diverged from PULP RI5CY in module names, CSR addresses, and Xpulp extensions.
This repo pins a stable, citable revision of the core the dissertation was
evaluated against, mirror-pushed before the redirect. Original author
attributions and the `upstream` remote are preserved.

## `se-integration` branch

On top of `master` (upstream PULP RI5CY):

**SE benchmark firmware**

- `tb/core/custom/se_bench.c` — the six PolyBench-derived kernels, in
  baseline / SE-pop / SE-push / dual-stream variants, gated by
  `BENCH_<KERNEL>`, `DATASET`, `VARIANT`. Also carries the STRIDE hooks:
  kernel-window markers, the L2 descriptor-table reader, and the in-system
  inference orchestration (all compile out when the STRIDE knobs are off, so
  the canonical performance binaries are unchanged).
- `tb/core/custom/bench.h` — performance-counter helpers (RI5CY CSRs
  `0xCC0`/`0xCC1`) and L2 result bookkeeping
- `tb/core/custom/link.ld` — adds `.stride_scratch`, a NOLOAD section outside
  the `.bss` zeroing range (keeps `crt0` from flooding the trace capture)
- `tb/core/Makefile.se_smoke` — build driver for `rv32imfcxpulpv2 -mabi=ilp32`

**STRIDE — trace-driven descriptor inference**

Infers Streaming Engine descriptors from an AXI bus trace of the *baseline*
kernel, with no source access and no hand-written descriptors, then
re-executes the kernel on the engine from the inferred table.

- `tb/core/custom/stride_infer.py` — the inference tool (reference
  implementation): six stages from packed trace to L2 descriptor table
- `tb/core/custom/stride_infer.c` / `.h` — C port of the same six stages.
  Builds two ways: freestanding (runs on the cluster core for the one-run
  self-configuring demo) or hosted with `-DSTRIDE_HOST` (regression harness,
  diffed word-for-word against the Python emitter)
- `tb/core/custom/stride_harness.py` — ground-truth measuring equipment for
  the development gates; *not* part of the ported pipeline

## Where it sits

Cloned into `ips/riscv/` by the top-level
[`pulp_streaming_engine`](https://github.com/goncalop00/pulp_streaming_engine)
fork.

## License

Solderpad Hardware License v0.51 (inherited from upstream).
