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

- `tb/core/custom/se_bench.c` — the six PolyBench-derived kernels, in
  baseline / SE-pop / SE-push / dual-stream variants, gated by
  `BENCH_<KERNEL>`, `DATASET`, `VARIANT`
- `tb/core/custom/bench.h` — performance-counter helpers (RI5CY CSRs
  `0xCC0`/`0xCC1`) and L2 result bookkeeping
- `tb/core/Makefile.se_smoke` — build driver for `rv32imfcxpulpv2 -mabi=ilp32`

## Where it sits

Cloned into `ips/riscv/` by the top-level
[`pulp_streaming_engine`](https://github.com/goncalop00/pulp_streaming_engine)
fork.

## License

Solderpad Hardware License v0.51 (inherited from upstream).
