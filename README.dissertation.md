# Dissertation fork — SE-bench firmware on the PULP RI5CY snapshot

A snapshot of the pre-handover
[`pulp-platform/riscv`](https://github.com/pulp-platform/riscv) (PULP RI5CY)
with the Streaming Engine benchmark firmware added, for the master's
dissertation:

> **Configurable Streaming Engine for RISC-V Systems**
> Gonçalo Pereira — Faculdade de Engenharia da Universidade do Porto (FEUP)

The upstream `README.md` is preserved alongside this file.

## Why a snapshot

The `pulp-platform/riscv` URL now redirects to
[`openhwgroup/cv32e40p`](https://github.com/openhwgroup/cv32e40p), which has
diverged from PULP RI5CY in module names, CSR addresses, and Xpulp
extensions. This repository pins a stable, citable revision of the original
core the dissertation was evaluated against, mirror-pushed before the
redirect. The `upstream` Git remote and all original author attributions are
preserved.

## The `se-integration` branch

The work branch adds, on top of `master` (upstream PULP RI5CY):

- `tb/core/custom/se_bench.c` — the six PolyBench-derived kernels evaluated
  in the dissertation, in baseline (BL), SE-pop, SE-push, and dual-stream
  variants, gated by `BENCH_<KERNEL>`, `DATASET`, and `VARIANT` flags.
- `tb/core/custom/bench.h` — performance-counter helpers (RI5CY CSRs
  `0xCC0`/`0xCC1`) and L2 result bookkeeping.
- `tb/core/Makefile.se_smoke` — build driver targeting
  `rv32imfcxpulpv2 -mabi=ilp32` for the Xpulp v2 multilib.

## Where it sits

Cloned into `ips/riscv/` by the top-level
[`pulp_streaming_engine`](https://github.com/goncalop00/pulp_streaming_engine)
fork through its `ips_list.yml` manifest.

## License

Inherits the Solderpad Hardware License v0.51 from the upstream repository.