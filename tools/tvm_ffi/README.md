# Prebuilt CuTe DSL kernels for Comfy Kitchen

The first provider implements rank-32 DeCo with NVFP4 Q/K, FP8 PV and BF16 input/output on Linux x86_64 B300. Build once per target and deploy the artifact directory with CK. Each process loads the compatible function on first use. CUDA architecture and SM count identify this provider's persistent schedule. Batch size, sequence length, head count and token tags are runtime inputs.

## Build and run

Run the commands below from Comfy Kitchen with a TensorRT-LLM clone in the sibling directory `../TensorRT-LLM`. Use a CUDA 13 build environment with PyTorch, CuTe DSL 4.8.1 (CUDA 13 libraries), apache-tvm-ffi 0.1.16, a C linker and B300 exposed as device zero. CuTe queries that GPU's shared-memory capacity while tracing the upstream V pass. The build takes its DeCo source from the pinned TensorRT-LLM checkout. Only a temporary copy is adapted to use Python's logger.

```bash
git -C ../TensorRT-LLM fetch origin refs/pull/22614/head
git -C ../TensorRT-LLM worktree add --detach ../trt-deco 6b529341af77f98e9c796510b03f0cdf7cf38128
export COMFY_KITCHEN_TVM_FFI_DIR="$PWD/build/ffi"
python tools/tvm_ffi/build_deco.py \
    --source ../trt-deco/tensorrt_llm/_torch/visual_gen/cute_dsl_kernels/blackwell/deco_attention \
    --output "$COMFY_KITCHEN_TVM_FFI_DIR"
python -m pytest tests/test_deco_ffi.py
```

On the runtime host install CK with its `tvm-ffi` extra alongside CUDA PyTorch, copy the complete bundle and point `COMFY_KITCHEN_TVM_FFI_DIR` at its root before starting Python. The bundle contains the target-specific module and one shared CuTe runtime library. TVM FFI supplies its own shared library. CK also looks in its package's `_kernels` directory when the environment variable is unset. For compiler-free installations, set `TVM_FFI_DISABLE_TORCH_C_DLPACK=1` to skip TVM FFI’s optional PyTorch adapter build. The standard tensor handoff supports the same operator. Restart Python after installing or replacing a bundle. Install modules only from a trusted source.

```python
import comfy_kitchen as ck

out = ck.deco_attention(q, k, v, token_tags=tags)  # BF16 [batch, heads, tokens, 128]
```

Integer tags of shape [N] or [1,N] control basis sampling. Zero denotes video/image, positive denotes other modalities, and negative excludes positions from the sample. PyTorch SDPA handles unsupported modes, missing optional modules and sequences up to 9,216 tokens. This crossover is a routing heuristic for B300. Long inference calls use the upstream whole-wave, paired-CTA and split-KV schedules. Warm the target shape and tag mode eagerly before CUDA graph capture. Tags and input data are read anew during replay.

## Adding a provider

A provider has three integration points.

1. **Build.** Give the exported function a stable symbol and the module a versioned filename. Export the compiled host function for each supported CUDA target on a compatible build host. The host function can launch one kernel or a whole chain on PyTorch's current stream.

   ```python
   export_module(compiled, "forward", target_dir / "my_op_v1.so")
   ```

2. **Register.** Expose the operator implementation in `comfy_kitchen.backends.tvm_ffi` and add it to that backend's existing capability map. Its CK `FunctionConstraints` rule checks the inputs and calls `_tvm_ffi.available("my_op_v1", x.device)`. The public operator selects an implementation with `registry.get_implementation`. Existing eager/CUDA implementations can participate in the same dispatch. Operators with an existing PyTorch schema and fake kernel can reuse them.
3. **Invoke.** In the implementation, allocate the output/workspace under CK's allocation context as appropriate, enter the input device guard, and invoke the symbol with tensors and runtime scalars.

   ```python
   with torch.cuda.device(x.device):
       path = _tvm_ffi.artifact("my_op_v1", x.device)
       forward = _tvm_ffi.function(path, "forward", x.device)
       forward(x, out)
   ```

Under the bundle root, `linux-x86_64-sm120/my_op_v1.so` serves SM120 devices. A schedule compiled for a specific SM count goes in e.g. `linux-x86_64-sm103-148/`; that directory takes precedence over the same architecture's general directory. Missing targets allow CK to select its next capable backend. Add a directory and a validated artifact to enable another architecture. A provider can install the same multi-architecture binary under each supported target. Exact capability matching prevents accidental cross-generation dispatch. Bump the filename version when the argument contract changes.

Artifact paths, modules, and callables are cached in process. Modules stay alive per device through CUDA graph replay. Broken selected modules and launch errors propagate. `ck.list_backends()["tvm_ffi"]` reports backend registration and its operators; availability of a particular variant depends on the input device and installed artifacts. `ck.disable_backend("tvm_ffi")` and `ck.use_backend("eager")` use the normal CK controls.

The draft uses a local artifact directory. Release wheels, CI publication, other platforms and GPU families require separate qualification.
