from .base import (
    BaseLayoutParams, QuantizedLayout, QuantizedTensor, dequantize_args, get_cuda_capability,
    get_layout_class, register_layout_class, register_layout_op,
)

# Backend initialization imports the packed storage helpers before dispatch is ready.
_exports = {
    "awq_w4a16": ("TensorCoreAWQW4A16Layout",),
    "convrot_w4a4": ("TensorCoreConvRotW4A4Layout", "convrot_w4a4_linear",
                    "dequantize_convrot_w4a4_weight", "quantize_convrot_w4a4_weight"),
    "fp8": ("TensorCoreFP8Layout",),
    "int8": ("TensorWiseINT8Layout",),
    "mxfp8": ("TensorCoreMXFP8Layout",),
    "nvfp4": ("TensorCoreNVFP4Layout",),
    "svdquant_w4a4": ("TensorCoreSVDQuantW4A4Layout", "svdquant_w4a4_can_share_quant",
                     "svdquant_w4a4_fuse_linear_weights", "svdquant_w4a4_fused_grouped_linear",
                     "svdquant_w4a4_grouped_linear"),
    "w4a8_int8": ("AsymW4A8Int8Layout", "dequantize_w4a8_int8_weight",
                 "quantize_w4a8_int8_weight", "w4a8_int8_linear"),
}
__all__ = [
    "BaseLayoutParams", "QuantizedLayout", "QuantizedTensor", "dequantize_args", "get_cuda_capability",
    "get_layout_class", "register_layout_class", "register_layout_op",
    *(name for names in _exports.values() for name in names),
]


def _load_layouts():
    from importlib import import_module

    for module, names in _exports.items():
        source = import_module("." + module, __name__)
        for name in names:
            value = getattr(source, name)
            globals()[name] = value
        layout = getattr(source, names[0])
        register_layout_class(layout.__name__, layout)
