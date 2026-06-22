# RI5CY — dissertation snapshot

> **This is a dissertation snapshot** of the pre-handover
> `pulp-platform/riscv` (now redirected to `openhwgroup/cv32e40p`).
> It carries the SE-bench firmware for the master's dissertation
> **Configurable Streaming Engine for RISC-V Systems** by Gonçalo Pereira (FEUP).
> See [`README.thesis.md`](README.thesis.md) for the historical context
> and the link back to the top-level repository.
> The upstream documentation is preserved below.

---

[![Build Status](https://travis-ci.com/pulp-platform/riscv.svg?branch=master)](https://travis-ci.com/pulp-platform/riscv)

## RI5CY: RISC-V Core

RI5CY is a small 4-stage RISC-V core. It started its life as a
fork of the OR10N CPU core that is based on the OpenRISC ISA.

RI5CY fully implements the RV32IMFC instruction set and many custom instruction
set extensions that improve its performance for signal processing applications.
It partially supports the privileged spec 1.10, USER MODE and Physical Memory Protection.

It has a custom debug support.

The core was developed as part of the [PULP platform](http://pulp.ethz.ch/) for
energy-efficient computing and is currently used as the processing core for
PULP and PULPino.

## Documentation

A datasheet that explains the most important features of the core can be found
in  the doc folder.
