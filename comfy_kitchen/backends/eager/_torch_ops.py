import torch

from ...float_utils import roundup
from ...registry import registry
from .quantization import DTYPE_CODE_TO_DTYPE

DTYPES = DTYPE_CODE_TO_DTYPE


def _register(name, schema, fake=None, *, target=None, dtype_arg=None, mutates=(), validate=None):
    target = target or name
    arguments = torch._C.parse_schema(name + schema).arguments
    names = tuple(arg.name for arg in arguments)
    defaults = {arg.name: arg.default_value for arg in arguments if arg.has_default_value()}

    def params(args, kwargs):
        return defaults | dict(zip(names, args, strict=False)) | kwargs

    def dispatch(*args, **kwargs):
        values = params(args, kwargs)
        if dtype_arg is not None:
            values[dtype_arg] = DTYPES[values.pop("output_dtype_code")]
        if validate is not None:
            validate(values)
        result = registry.get_implementation(target, kwargs=values)(**values)
        return None if mutates else result

    op = torch.library.custom_op("comfy_kitchen::" + name, dispatch, schema=schema, mutates_args=mutates)
    op.register_fake(lambda *args, **kwargs: None if fake is None else fake(params(args, kwargs)))


def _like(name, dtype=None):
    return lambda v: torch.empty_like(v[name], dtype=dtype(v) if callable(dtype) else dtype)


def _dtype(v):
    return DTYPES[v["output_dtype_code"]]


def _projection(v, source="x", weight="weight"):
    x = v[source]
    return x.new_empty((*x.shape[:-1], v[weight].size(0)), dtype=_dtype(v))


def _conv_shape(v):
    x, w = v["x"], v["weight"]
    axes = tuple((length - kernel) // step + 1
                 for length, kernel, step in zip(x.shape[2:], w.shape[2:], v["stride"], strict=True))
    return (x.size(0), w.size(0), *axes)


def _norm_shape(v):
    b, c, t, h, w = v["x"].shape
    left, right, top, bottom, front = v["pad"]
    return b, c, t + front, h + top + bottom, w + left + right


def _channels_last(shape):
    return lambda v: torch.empty(shape(v), device=v["x"].device, dtype=v["x"].dtype,
                                 memory_format=torch.channels_last_3d)


def _validate_out(name, shape, condition):
    def validate(v):
        if condition(v):
            out, x = v["out"], v["x"]
            expected = shape(v)
            if (out.shape, out.dtype, out.device) != (expected, x.dtype, x.device):
                raise ValueError(f"{name}: out must be {expected} {x.dtype} on {x.device}")
    return validate


def _fake_block_quant(size, packed, scale_dtype):
    def fake(v):
        x = v["x"]
        rows, cols = x.shape
        if v["pad_16x" if packed else "pad_32x"]:
            rows, cols = roundup(rows, size), roundup(cols, size)
        data = x.new_empty((rows, cols // 2 if packed else cols),
                           dtype=torch.uint8 if packed else torch.float8_e4m3fn)
        scales = x.new_empty((roundup(rows, 128), roundup(cols // size, 4)), dtype=scale_dtype())
        return data, scales
    return fake


def _fake_int8(name, rows=True):
    def fake(v):
        x = v[name]
        shape = (*x.shape[:-1], 1) if rows else ()
        return torch.empty_like(x, dtype=torch.int8), x.new_empty(shape, dtype=torch.float32)
    return fake


def _fake_svd(v):
    x = v["x"]
    m, k = x.shape
    m = roundup(m, v["pad_size"])
    return (x.new_empty((m, k // 2), dtype=torch.int8), x.new_empty((k // 64, m)),
            x.new_empty((m, v["lora_down"].size(1)), dtype=torch.float32))


def _fake_svd_mm(v):
    wgt = v["wgt"]
    n = wgt.size(0) * (128 if wgt.ndim == 4 else 1)
    return v["act"].new_empty((v["act"].size(0), n), dtype=v["lora_up"].dtype)


for _name in ("adaln", "rms_adaln"):
    _register(_name, "(Tensor x, Tensor scale, Tensor shift, float eps) -> Tensor", _like("x"))

for _variant in ("", "_split_half"):
    for _rms in (False, True):
        for _single in (False, True):
            _name = ("rms_rope" if _rms else "apply_rope") + _variant + ("1" if _single else "")
            _inputs = ("x",) if _single else (("q", "k") if _rms else ("xq", "xk"))
            _options = "Tensor freqs_cis"
            if _rms:
                _options += ", Tensor scale" if _single else ", Tensor q_scale, Tensor? k_scale=None"
                _options += ", float epsilon=1e-06"
                if _variant and not _single:
                    _options += ", SymInt rot_dim=0"
            _arguments = ", ".join(f"Tensor {arg}" for arg in _inputs)
            _result = "Tensor" if _single else "(Tensor, Tensor)"
            _fake = _like("x") if _single else lambda v, names=_inputs: tuple(torch.empty_like(v[arg]) for arg in names)
            _register(_name, f"({_arguments}, {_options}) -> {_result}", _fake)
            _mutable = ", ".join(f"Tensor({alias}!) {arg}" for alias, arg in zip("ab", _inputs))
            _register(_name + "_", f"({_mutable}, {_options}) -> ()", mutates=_inputs)

_conv = "Tensor x, Tensor weight, Tensor? bias, Tensor? residual, SymInt[] stride"
_register("fp16_conv3d", f"({_conv}) -> Tensor", _channels_last(_conv_shape))
_register("fp16_conv3d_out", f"({_conv}, Tensor(a!) out) -> ()", mutates=("out",),
          validate=_validate_out("fp16_conv3d", _conv_shape, lambda v: min(v["stride"]) >= 1))

_norm = "Tensor x, Tensor? weight, Tensor? bias, SymInt num_groups, float eps, SymInt[] pad, bool silu, bool zero_pad"
_register("group_norm_silu_pad3d", f"({_norm}, Tensor? stats) -> Tensor", _channels_last(_norm_shape))
_register("group_norm_silu_pad3d_out", f"({_norm}, Tensor(a!) out, Tensor? stats) -> ()",
          mutates=("out",), validate=_validate_out("group_norm_silu_pad3d", _norm_shape, lambda v: min(v["pad"]) >= 0))
_register("group_norm_stats3d", "(Tensor x, SymInt num_groups, float eps) -> Tensor",
          lambda v: v["x"].new_empty((v["x"].size(0) * v["x"].size(2), v["num_groups"], 2), dtype=torch.float32))

_register("na3d", "(Tensor q, Tensor k, Tensor v, SymInt[] kernel_size, bool[] is_causal, float? scale) -> Tensor",
          _like("v"))
_register("sol_attn", "(Tensor q, Tensor k, Tensor v, float tau, float? scale, SymInt[] sink_blocks, "
          "SymInt[] sink_q, Tensor? key_bias, float topk_ratio, bool tail, Tensor? block_len, "
          "Tensor? coarse_gate, SymInt token_aug=0) -> Tensor", lambda v: v["v"].new_empty(v["v"].shape))

for _prefix in ("quantize", "dequantize"):
    _register(_prefix + "_fp8", "(Tensor x, Tensor scale, SymInt output_dtype_code) -> Tensor",
              _like("x", _dtype), target=_prefix + "_per_tensor_fp8", dtype_arg="output_type")

_register("quantize_nvfp4", "(Tensor x, Tensor per_tensor_scale, float epsilon, bool pad_16x, bool hi_first) -> (Tensor, Tensor)",
          _fake_block_quant(16, True, lambda: torch.float8_e4m3fn))
_register("dequantize_nvfp4", "(Tensor qx, Tensor per_tensor_scale, Tensor block_scales, SymInt output_dtype_code, "
          "bool hi_first) -> Tensor", lambda v: v["qx"].new_empty((v["qx"].size(0), 2 * v["qx"].size(1)), dtype=_dtype(v)),
          dtype_arg="output_type")
_register("scaled_mm_nvfp4", "(Tensor a, Tensor b, Tensor tensor_scale_a, Tensor tensor_scale_b, "
          "Tensor block_scale_a, Tensor block_scale_b, Tensor? bias, SymInt output_dtype_code, Tensor? alpha) -> Tensor",
          lambda v: _projection(v, "a", "b"), dtype_arg="out_dtype")
_register("quantize_mxfp8", "(Tensor x, bool pad_32x) -> (Tensor, Tensor)",
          _fake_block_quant(32, False, lambda: torch.float8_e8m0fnu))
_register("dequantize_mxfp8", "(Tensor qx, Tensor block_scales, SymInt output_dtype_code) -> Tensor",
          _like("qx", _dtype), dtype_arg="output_type")
_register("scaled_mm_mxfp8", "(Tensor a, Tensor b, Tensor block_scale_a, Tensor block_scale_b, Tensor? bias, "
          "SymInt output_dtype_code) -> Tensor", lambda v: _projection(v, "a", "b"), dtype_arg="out_dtype")

_register("quantize_int8_tensorwise", "(Tensor x) -> (Tensor, Tensor)", _fake_int8("x", False))
_register("quantize_int8_rowwise", "(Tensor x) -> (Tensor, Tensor)", _fake_int8("x"))
_register("quantize_int8_convrot_weight", "(Tensor weight, SymInt group_size) -> (Tensor, Tensor)", _fake_int8("weight"))
for _suffix, _group in (("simple", ""), ("convrot_weight", ", SymInt group_size")):
    _name = "dequantize_int8_" + _suffix
    _args = "Tensor q, Tensor scale" + _group
    _register(_name, f"({_args}) -> Tensor", _like("q", torch.float32))
    _register(_name + "_dtype", f"({_args}, SymInt output_dtype_code) -> Tensor", _like("q", _dtype))

_register("dequantize_int8_embedding", "(Tensor q, Tensor scale, Tensor indices, SymInt group_size, "
          "SymInt output_dtype_code) -> Tensor",
          lambda v: v["q"].new_empty((*v["indices"].shape, v["q"].size(-1)), dtype=_dtype(v)))
_register("int8_linear", "(Tensor x, Tensor weight, Tensor weight_scale, Tensor? bias, SymInt output_dtype_code, "
          "bool convrot=False, SymInt convrot_groupsize=256, str? input_act=None, Tensor? input_act_weight=None, "
          "float input_act_eps=0.0, Tensor? residual=None, Tensor? residual_scale=None) -> Tensor",
          _projection, dtype_arg="out_dtype")

_register("gemv_awq_w4a16", "(Tensor x, Tensor qweight, Tensor wscales, Tensor wzeros, Tensor? bias=None, "
          "SymInt group_size=64) -> Tensor",
          lambda v: v["x"].new_empty((*v["x"].shape[:-1], v["wscales"].size(1)), dtype=v["wscales"].dtype))
_register("quantize_svdquant_w4a4", "(Tensor x, Tensor smooth, Tensor lora_down, SymInt pad_size=256, "
          "bool act_unsigned=False, Tensor? lora_x=None) -> (Tensor, Tensor, Tensor)", _fake_svd)
_register("scaled_mm_svdquant_w4a4", "(Tensor act, Tensor wgt, Tensor ascales, Tensor wscales, "
          "Tensor lora_act_in, Tensor lora_up, Tensor? bias=None, bool act_unsigned=False) -> Tensor", _fake_svd_mm)
