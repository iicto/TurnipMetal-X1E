<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
<div align="center">

# TurnipMetal

**Apple's Metal, running natively on Qualcomm Adreno GPUs**

A complete Metal driver for Adreno: user-space driver, shader compiler and the core of the kernel driver.<br>
The system loads it like any other GPU. The desktop, applications and machine learning frameworks run unchanged.

![Metal](https://img.shields.io/badge/Metal-3%20%7C%204-lightgrey) ![GPU](https://img.shields.io/badge/GPU-Adreno%20830%20%7C%20X1--85-red) ![tests](https://img.shields.io/badge/conformance-358%2F358-brightgreen) [![license](https://img.shields.io/badge/license-BSD--2--Clause--Patent-blue)](LICENSE)

[Status](#status) · [Performance](#performance) · [Architecture](#architecture) · [Approaches compared](#approaches-compared) · [Porting](#porting) · [Building](#building) · [中文](README.zh-CN.md)

<a href="docs/images/metal.en.jpg"><img src="docs/images/tablet.en.jpg" alt="A Metal application on a Snapdragon 8 Elite tablet" width="100%"></a>

<sub>The screen is a capture from the device, the body is an illustration</sub>

| 358 / 358 | about 4,500 | 32 µs | 75 tokens/s |
| :---: | :---: | :---: | :---: |
| conformance cases pass on the device | MotionMark 1.3.1 (Safari) | to submit a job and wait for it | Qwen3 0.6B on the tablet (MLX) |

</div>

## Highlights

- **Metal 3 and Metal 4**: hardware ray tracing, mesh shaders, tile shaders, sparse resources, function pointers and the machine learning encoder. Both interfaces share one recording layer, so resources, barriers and synchronisation are implemented once.
- **Straight to machine code**: shaders go from Metal's intermediate code (AIR) to Adreno machine code, without SPIR-V and without a translation to Vulkan. Compilation runs in the system's compiler service and fills the system's shader cache.
- **Built on Mesa**: tiled rendering, framebuffer compression and hardware errata come from Mesa's Turnip and ir3, which upstream maintains.
- **Kernel core included**: memory reclaim, timelines across processes, preemption between hardware queues and fair scheduling by GPU time are all independent of the chip. A hardware driver implements a single header.
- **Graphics and compute**: OpenGL, OpenCL and WebGPU, as well as PyTorch, MLX and llama.cpp.
- **Compact**: about 23,000 lines in user space, with no runtime switches and no branches for particular applications or devices, the system's compositor aside.

## Status

✅ supported　🟡 partially supported, or port in progress

### GPUs and devices

| GPU | Chip | Device | Status |
| --- | --- | --- | --- |
| Adreno 830 | Snapdragon 8 Elite (SM8750) | OnePlus Pad 2 Pro, OPPO Pad 4 Pro and OnePlus Pad 3, macOS 27 | ✅ in daily use |
| Adreno X1-85 (`0x43050c01`) | Snapdragon X Elite (X1E-78-100) | Lenovo Yoga Slim 7x (83ED), macOS 27.3 (`26C60`, `x1e-native-metal=2`) | ✅ 358/358 conformance PASS, 407.3M rays/s, FP32 3.74 / FP16 4.28 TFLOPS, SGEMM 91.08 GFLOPS, GB7 Metal 15,660 / OpenCL 11,365 |
| Adreno 830 | Snapdragon 8 Elite (SM8750) | OnePlus 13, macOS 27 | 🟡 port in progress |

All Snapdragon 8 Elite devices have the same GPU and share one driver bundle. The hardware driver is in [onepluspad-2pro-macos](https://github.com/yzddmr6/onepluspad-2pro-macos); the Snapdragon X Elite (Adreno X1-85 / A7XX) kernel hardware adapter (`X1ETurnipHw` + 4-ring preemption + GPU_SMMU PRR) is in [iicto/Snapdragon-Hackintosh](https://github.com/iicto/Snapdragon-Hackintosh) (`unified-20261226`). A new device brings only its firmware and glue code. See [Porting](#porting).

### Features

| Area | Status | What is supported |
| --- | :---: | --- |
| Rendering | ✅ | Tessellation, multisampling with up to eight samples and custom positions, programmable blending, raster order groups, barycentric coordinates, rasterization rate maps, vertex amplification |
| Mesh shaders | ✅ | Object and mesh functions, also with counts that the GPU writes |
| Ray tracing | ✅ | On the GPU's ray tracing unit: intersectors, ray queries, intersection functions, nested instances, refitting and compaction |
| Tile shaders and imageblocks | 🟡 | Implicit and explicit layouts, threadgroup memory of a pass; one sample a pixel |
| GPU-driven rendering | ✅ | Indirect command buffers whose draws and dispatches the GPU can write |
| Compute | ✅ | SIMD-group matrices, 64-bit atomics, function pointers and tables, dynamic libraries |
| Resources | ✅ | Sparse buffers and textures, argument buffers, heaps, events and surfaces shared between processes |
| Metal 4 | ✅ | Queues, argument tables, compiler, archives, barriers, timestamps, texture view pools, tensors and the machine learning encoder |
| OpenGL, OpenCL | ✅ | Through the system's own renderers |

The driver reports the GPU families Apple 1–3, Mac 1–2, Common 1–3 and Metal 3–4. [Architecture](docs/ARCHITECTURE.md#not-supported) has the exact limits of each area.

## Performance

OnePlus Pad 2 Pro, default settings, one version of the system and the driver:

| Measurement | Result |
| --- | ---: |
| Scrolling a web page | 115 fps (120 Hz display) |
| MotionMark 1.3.1 (Safari, browserbench.org) | about 4,500 |
| Submitting a job and waiting for it | 32 µs |
| First use of the GPU by an application | 20 ms |
| MLX, Qwen3 0.6B (4-bit) | 75 tokens/s |
| MLX single-precision matrix multiplication, 2048 × 2048 | 286 GFLOPS |

[Testing](docs/TESTING.md) describes how these are measured.

### Adreno X1-85 (Lenovo Yoga Slim 7x, macOS 27.3 `26C60`)

Same machine (`X1E-78-100`, 32 GB LPDDR5X-8448, AC power, performance mode; historical columns: 3-run median locked at OPP11; latest `65dd592` column: single-run clean build under AC performance DCVS):

| Measurement | Mode 1 (`NativeMetal V2`) | Mode 2 (`TurnipMetal` initial) | Mode 2 (`128-wide` + `0057-v7`) | Mode 2 latest (`Compute Opt` + `RO-SSBO-ISAM`, `65dd592`) | Change (latest vs initial / vs `0057-v7` / vs Mode 1) |
| --- | ---: | ---: | ---: | ---: | :--- |
| `BENCH_ALU_FP32` | 1.893 TFLOPS | 0.559 TFLOPS | 3.669 TFLOPS (DCVS 3.673) | **3.743 TFLOPS** | **6.70× / +2.0% / 1.98×** |
| `BENCH_ALU_FP16` | 3.740 TFLOPS | 0.580 TFLOPS | 4.268 TFLOPS (`f16_u4_constbuf` 7.478) | **4.280 TFLOPS** | **7.38× / +0.3% / +14.4%** |
| `BENCH_BW_SCALAR` | 81.25 GB/s (peak 95.56) | 70.59 GB/s | **96.44 GB/s** (peak 99.40) | 66.14 GB/s (DCVS) | −6.3% / −31.4% (DCVS) / −18.6% |
| `BENCH_BW_VEC4` | 84.03 GB/s (peak 95.83) | 68.51 GB/s | **93.86 GB/s** (peak 97.37) | 71.01 GB/s (DCVS) | +3.6% / −24.3% (DCVS) / −15.5% |
| `BENCH_SGEMM_1024` | 97.21 GFLOPS | 80.81 GFLOPS | 82.29 GFLOPS | **91.08 GFLOPS** (`C[0]=107.52`, `isam=0xb`) | **+12.7% / +10.7%** / 93.7% of Mode 1 |
| `BENCH_BLUR3K_6PASS` | 1.20 ms (835.5 FPS) | 1.08 ms (925.8 FPS) | **1.03 ms (968.6 FPS)** | **1.11 ms (900.7 FPS)** | faster than Mode 1 (−7.5%) |
| `BENCH_SUBMIT_SYNC_100` | 36.58 µs/submit | 27.70 µs/submit | **22.69 µs/submit** | **30.79 µs/submit** | lower than Mode 1 (**−15.8%**) |
| `BENCH_DISPATCH_INDEP_500` | 2.07 µs/dispatch | 2.03 µs/dispatch | **1.44 µs/dispatch** | **1.68 µs/dispatch** | faster than Mode 1 (**−18.8%**) |
| `BENCH_DISPATCH_RAW_500` | 1.97 µs/dispatch | 4.42 µs/dispatch | 3.61 µs/dispatch | **2.06 µs/dispatch** | **−53.4% / −42.9%** / ≈ Mode 1 |
| Geekbench 7.1.2 Metal | 21,365 | 12,450 | 13,467 (13,474 / 13,467 / 13,313) | **15,660** | **+25.8% / +16.3%** / −26.7% |
| Geekbench 7.1.2 OpenCL | 16,419 | 12 | 9,166 (9,196 / 9,157 / 9,166) | **11,365** | **fixed from 12 / +24.0%** / −30.8% |
| `metal-conformance` / `pixel_regression` | — / 21/21 | 358/358 / 21/21 | 358/358 / 21/21 | **358/358 (0 fail) / 21/21 PASS** | **0 GPU Reset**, `Poisoned=No` |

<sub>`0057-v7` combines A7XX compute-loop shared-register MAD avoidance, odd/even 2-bank 3-way conflict avoidance in `ir3_ra`, and pure-FP 2-const preheader hoisting with zero `xor.b` washing and zero register/wave-count regressions. Latest `65dd592` builds on upstream `v1.1.0` + Compute NIR optimization pipeline + Mesa `0073`/`0074`, adding `load_global_constant*` / `vec4` record-load slice & `mov(load_const)` matching, exact read-only `writtenBuffers` narrowing (unlocking MPS CNN kernels & removing false barriers), `ishl`/`imul` 32-bit constant high-bit fixes, read-only `load_ssbo` loop flattening, same-dispatch alias guards, and tile-shader exclusion (ISAM activation: Metal 98.6%, OpenCL 100.0%). Latest bandwidth numbers (`66.14 / 71.01 GB/s`) were measured under default DCVS clocks without locking OPP11.</sub>

## Architecture

```mermaid
flowchart TB
    subgraph app["Application process"]
        framework["Metal.framework (system)"] --> driver["driver<br/>Metal's rules"]
        driver --> backend["backend<br/>Adreno's rules, with Mesa's Turnip"]
    end
    subgraph service["The system's Metal compiler service"]
        compiler["compiler<br/>AIR → NIR → machine code"]
    end
    subgraph kernel["XNU kernel"]
        core["kernel<br/>memory, timelines, scheduling"]
        chip["hardware driver (from the system project)<br/>power, rings, recovery"]
        core -- "GpuHardware.h" --> chip
    end
    framework -- "shaders not in the cache" --> compiler
    compiler -- "shader_abi.h" --> driver
    backend -- "gpu_abi.h" --> core
    chip --> hw["Adreno"]
```

Three principles:

1. **One owner for each fact.** Only the kernel decides when memory can be reclaimed; one header defines the state that affects machine code.
2. **Nothing is rewritten that the system or upstream already has.** Command buffer state, reflection and caching belong to Metal.framework, hardware details to Mesa.
3. **A difference lives in one place.** Another chip, system or device each has its place; the rest of the code does not need to know.

| Directory | Responsibility |
| --- | --- |
| `gpu_abi.h`, `shader_abi.h` | The two interfaces: user space and kernel, compiler and driver |
| `driver/` | Metal's objects: resources, encoders, pipelines, barriers |
| `backend/` | Turns what is to be drawn into Adreno commands |
| `compiler/` | Compiles shaders |
| `mesa/` | Patches to Mesa |
| `kernel/` | Memory, timelines, scheduling; `GpuHardware.h` states what it needs of the hardware |

## Approaches compared

| | Translation to Vulkan | A command stream of its own | **TurnipMetal** |
| --- | --- | --- | --- |
| Shaders | AIR → SPIR-V → NIR → machine code | AIR → NIR → machine code, with its own parser and optimiser | AIR → NIR → machine code, parsed by upstream LLVM |
| Compiled in | the application | the application | the system's compiler service, cached by the system |
| Hardware details | Mesa, behind a translation layer | implemented and maintained by the project | Mesa, called directly |
| Command buffers, reflection, cache | its own | its own | from Metal.framework |
| User-space code | about 54,000 lines | about 179,000 lines | **about 23,000 lines** |
| Submitting a job and waiting for it | 204 µs | 67 µs | **32 µs** |
| Suited to | bringing up a new GPU quickly | deep tuning for one GPU | a complete desktop system, maintained for years |

All measured on the same tablet; the conditions are in [Architecture](docs/ARCHITECTURE.md).

## Porting

On the OnePlus Pad 2 Pro, OPPO Pad 4 Pro and OnePlus Pad 3, install [onepluspad-2pro-macos](https://github.com/yzddmr6/onepluspad-2pro-macos); the driver is included. For anything else, start with the [porting guide](docs/PORTING.md):

| Target | What to provide | What stays as it is |
| --- | --- | --- |
| Another Snapdragon 8 Elite device | GPU firmware and glue code | TurnipMetal and the hardware driver |
| Another Adreno GPU | A hardware driver that implements `kernel/GpuHardware.h` | Driver, compiler and scheduler; Mesa handles the differences in shaders and command streams |
| Another Apple system | A kernel that implements `gpu_abi.h`, which can use `kernel/` as it is | Compiler and backend |

## Building

```bash
tools/build            # makes build/TurnipMetal.bundle
tools/test             # every test that needs no device
```

Builds on Linux with the toolchain in a container; the macOS SDK has to be taken from Xcode. Each [release](../../releases) carries the bundle that passed the full test run on hardware.

## Contributing

Ports to new devices, chips and systems are welcome. Please read [Contributing](CONTRIBUTING.md) first: the core knows no particular device, and a feature that is claimed needs results from hardware.

## Acknowledgements

TurnipMetal builds on:

- [Mesa](https://mesa3d.org/) and freedreno, whose Turnip and ir3 do the hardest part;
- [LLVM](https://llvm.org/), which reads Metal's intermediate code;
- [ArmSmmu4K](https://github.com/UniXNU/ArmSmmu4K) by UniXNU: page tables;
- [Adreno830](https://github.com/Shad0w23333/Adreno830) by Shad0w23333, the hardware driver that the kernel core grew on;
- Leo Zhang, HuJK, Thxsry, Snapintosh and all contributors.

Related: [AetherMetal](https://github.com/AristraHane/AetherMetal) brings TurnipMetal to iOS 27 and the Adreno 840.

[NOTICE](NOTICE) has the full list.

## License

[BSD-2-Clause-Patent](LICENSE). `kernel/` and the patches to Mesa are MIT; the SPDX line of each file decides.

Not affiliated with Apple, Qualcomm or the Mesa project. Metal, macOS and iOS are trademarks of Apple Inc.; Adreno and Snapdragon are trademarks of Qualcomm.
