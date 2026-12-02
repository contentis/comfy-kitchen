# Prebuilt CUDA operators using TVM FFI

CUDA owns operator dispatch. TVM FFI loads the selected operator library and passes tensors and the current CUDA stream to its compiled host function. DeCo is the first provider. Its CuTe DSL implementation consumes BF16 BHND inputs with head dimension 128 and uses NVFP4 Q/K and FP8 PV.

## Artifact layout

Each artifact has an operator ABI version and a normalized Python platform tag in its filename. CUDA targets are exported functions inside that file. For example, a Linux x86-64 bundle contains:

```text
deco_attention_v1.linux_x86_64.so
lib/libcute_dsl_runtime.so
```

| Host | Filename convention |
|---|---|
| Linux x86-64 | `deco_attention_v1.linux_x86_64.so` |
| Linux ARM64 | `deco_attention_v1.linux_aarch64.so` |
| Windows x64 | `deco_attention_v1.win_amd64.dll` |
| Windows ARM64 | `deco_attention_v1.win_arm64.dll` |

The tag describes the host OS and CPU. The prototype uses the plain Linux tag; a manylinux compatibility claim requires a suitable build environment and audit. One Linux x86-64 library containing SM100/148 and SM103/148 exports passed 22 focused tests on each of B200 and B300. Linking the two objects with CUDA devices hidden produced the identical library. Linux ARM64 execution is unqualified. The linker currently produces Linux ELF libraries. Windows entries above specify the discovery convention. Windows DLL build and execution are unqualified, and the pinned CuTe compiler has no Windows ARM64 wheel.

## Build and deploy

Use a native Linux build host with CUDA 13, PyTorch, CuTe DSL 4.8.1 (CUDA 13 libraries), apache-tvm-ffi 0.1.16, and a C linker. From the CK checkout, with a sibling TensorRT-LLM clone:

```bash
git -C ../TensorRT-LLM fetch origin refs/pull/22614/head
git -C ../TensorRT-LLM worktree add --detach ../trt-deco 6b529341af77f98e9c796510b03f0cdf7cf38128
DECO_SOURCE=../trt-deco/tensorrt_llm/_torch/visual_gen/cute_dsl_kernels/blackwell/deco_attention
```

1. On each GPU build worker, expose the intended B200 or B300 as device zero. CuTe queries that GPU’s shared-memory capacity during tracing; the persistent schedule specializes on its SM count. Save the object from each worker:

   ```bash
   python tools/tvm_ffi/build_deco.py --source "$DECO_SOURCE" --objects-only --output objects
   ```

2. Collect the objects for **one host platform** and link once using the same pinned toolchain:

   ```bash
   python tools/tvm_ffi/export_module.py --name deco_attention_v1 --output bundle objects/*.o
   ```

   For a single target, `build_deco.py --source "$DECO_SOURCE" --output bundle` combines both steps. CI can reuse the resulting bundle across compatible Python wheel jobs. Repeat the host build for a different CPU or OS. This prototype does not publish artifacts from release CI.

3. Install CK with the `tvm-ffi` extra alongside CUDA PyTorch. Deploy the whole trusted bundle and set its path **before** importing CK:

   ```bash
   export COMFY_KITCHEN_TVM_FFI_DIR="$PWD/bundle"
   export TVM_FFI_DISABLE_TORCH_C_DLPACK=1
   python -m pytest tests/test_deco_ffi.py
   ```

   The second variable disables TVM FFI's optional PyTorch adapter build on compiler-free hosts. TVM FFI supplies its own shared library. CK also looks in its package’s `_kernels` directory when the bundle path is unset. Restart the process after replacing an installed bundle.

## Add a function

- **Export** each implementation under `<function>_sm<major><minor>`. Append `_<sm_count>` only for a schedule that needs it. Use a unique function name in `compiled.export_to_c(..., function_name=...)` for each variant and save it as `<function-variant>.<host-tag>.o`. Link them with the helper above.
- **Register** the operation in the CUDA backend when its host artifact and TVM FFI runtime are installed. Its constraints check inputs and call `_tvm_ffi.available(module_name, function_name, x.device)`. Existing native-extension operations still require the native extension.
- **Invoke** the selected symbol from the PyTorch operator, with its normal device and allocation handling:

  ```python
  with torch.cuda.device(x.device):
      forward = _tvm_ffi.function("my_op_v1", "forward", x.device)
      forward(x, out)
  ```

The loader prefers the exact SM-count variant, then the architecture-wide variant. If neither exists, registry dispatch can fall back to eager. Missing optional bundles also preserve eager execution. Errors loading an installed module or running a selected function propagate. A process retains loaded modules and resolved symbols per device. Warm up eagerly before CUDA graph capture.

`ck.disable_backend("cuda")` disables the accelerated route. `ck.use_backend("eager")` selects PyTorch. DeCo’s public API, optional token tags, shape checks and short-sequence routing are independent of the packaging.
