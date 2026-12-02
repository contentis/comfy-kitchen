# TVM FFI for CUDA operators

## Build and test DeCo

Use Linux with CUDA 13, PyTorch, CuTe DSL 4.8.1, apache-tvm-ffi 0.1.16, and a C linker.
Expose a B200 (SM100), B300 (SM103), RTX Blackwell (SM120), or GB10 (SM121) as device zero.
CuTe reads GPU properties during tracing. SM120 and SM121 share the NVFP4 kernel source
and export separate architecture-specific entries.

```bash
python -m comfy_kitchen.backends.cuda.deco_cute.build --output bundle
export COMFY_KITCHEN_TVM_FFI_DIR="$PWD/bundle"
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1
python -m pytest tests/test_deco_ffi.py
```

For multiple GPU targets, build with `--objects-only --output objects` on each worker,
then link the objects for one host platform together.

```bash
python -m comfy_kitchen._build.tvm_ffi --name deco_attention_v1 --output bundle objects/*.o
```

Deploy the shared library and its sibling `lib/` directory together. Install CK with the
`tvm-ffi` extra and set the bundle path before importing CK. The tested host tags are
`linux_x86_64` (SM120) and `linux_aarch64` (SM121). Warm up the operator before CUDA Graph capture.

Other CUDA providers can call `comfy_kitchen._build.tvm_ffi.export_cute` with their
host function and argument descriptors. Use `<function>_sm<major><minor>` as the
exported symbol, with optional `_<sm_count>` for device-specific schedules.
Generic inline PTX helpers live in `comfy_kitchen.backends.cuda.cute.ptx`.

## DeCo provenance

Derived from [TensorRT-LLM DeCo PR #22614](https://github.com/NVIDIA/TensorRT-LLM/pull/22614),
revision `6b529341af77f98e9c796510b03f0cdf7cf38128`, under Apache-2.0.
Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
CK shortened the headers, omitted unused architecture and eager paths,
and added the AOT host adapter and build entry point.
