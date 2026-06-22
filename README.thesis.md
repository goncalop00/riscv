# Dissertation fork — SE-bench firmware on the PULP RI5CY snapshot

This repository is a snapshot of the pre-handover
[`pulp-platform/riscv`](https://github.com/pulp-platform/riscv) (PULP RI5CY)
with the Streaming Engine benchmark firmware added, for the master's
dissertation:

> **Configurable Streaming Engine for RISC-V Systems**
> Gonçalo Pereira — Faculdade de Engenharia da Universidade do Porto (FEUP)

The upstream `README.md` is preserved alongside this file.

## Historical context

In 2020 the PULP-Platform team transferred RI5CY maintenance to the OpenHW
Group, where the core continued as
[`openhwgroup/cv32e40p`](https://github.com/openhwgroup/cv32e40p). The
original `pulp-platform/riscv` URL on GitHub now silently redirects to
`cv32e40p`, but the two are not interchangeable: `cv32e40p` has diverged in
module names, CSR addresses, and Xpulp extensions. The dissertation
firmware targets the original PULP RI5CY interface and the Xpulp v2 multilib.

This repository preserves a Git-level snapshot of the pre-handover
`pulp-platform/riscv` state, mirror-pushed before the redirect was in place,
so that the dissertation can pin a stable revision of the core it was
actually evaluated against. The `master` branch is the upstream PULP RI5CY
master at the time of mirroring; the `se-integration` branch adds the
SE-bench firmware on top.

## Dissertation branch

Work branch: **`se-integration`**

It adds, on top of `master`:

- `tb/core/custom/se_bench.c` — the six PolyBench-derived kernels evaluated
  in Chapter 9 of the dissertation, gated by `BENCH_<KERNEL>`, `DATASET`,
  and `VARIANT` compile-time flags. Implements baseline (BL), SE-pop,
  SE-push, and dual-stream variants per kernel.
- `tb/core/custom/bench.h` — performance counter (PCER) helpers for RI5CY
  CSRs `0xCC0`/`0xCC1` plus result-slot bookkeeping in L2 at
  `0x1C07E000`.
- `tb/core/custom/se_in1_iso.c` — standalone smoke test for the SE `in1`
  read-stream isolation diagnostic of Chapter 8.
- `tb/core/Makefile.se_smoke` — build driver with `KERNEL=<name|all>`,
  `DATASET`, and `BENCH_VARIANT` knobs. Targets `rv32imfcxpulpv2 -mabi=ilp32`
  to engage the Xpulp v2 floating-point multilib.

## Where it sits in the chain

Cloned into `ips/riscv/` by the top-level
[`pulp_streaming_engine`](https://github.com/goncalop00/pulp_streaming_engine)
fork through its `ips_list.yml` manifest.

## Provenance

The historical `pulp-platform/riscv` URL is preserved as the `upstream` Git
remote. Because GitHub's web UI now redirects that URL to `cv32e40p`, the
mirror push was the cleanest way to preserve a stable, citable revision of
the actual PULP RI5CY tree. All original author attributions are intact in
the Git history.

## License

Inherits the Solderpad Hardware License v0.51 from the upstream repository.