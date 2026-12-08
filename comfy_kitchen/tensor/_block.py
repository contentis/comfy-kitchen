import logging

from ._layout import ScaledLayout, is_layout, register_matmul


class BlockLayout(ScaledLayout):
    MIN_SM_VERSION = (10, 0)
    pack = 1

    @classmethod
    def get_padded_shape(cls, orig_shape: tuple[int, ...]) -> tuple[int, ...]:
        if len(orig_shape) != 2:
            raise ValueError(f"{cls.format} requires 2D shape, got {len(orig_shape)}D")
        size = cls.block
        return tuple((n + size - 1) // size * size for n in orig_shape)

    @classmethod
    def get_storage_shape(cls, orig_shape: tuple[int, ...]) -> tuple[int, ...]:
        rows, cols = cls.get_padded_shape(orig_shape)
        return rows, cols // cls.pack

    @classmethod
    def get_logical_shape_from_storage(cls, storage_shape: tuple[int, ...]) -> tuple[int, ...]:
        return storage_shape if cls.pack == 1 else (storage_shape[0], storage_shape[1] * cls.pack)

    @classmethod
    def _shape(cls, tensor):
        if tensor.ndim != 2:
            raise ValueError(f"{cls.format} requires 2D tensor, got {tensor.ndim}D")
        return tuple(tensor.shape)


def register_block_projection(cls, project, ops):
    logger = logging.getLogger(cls.__module__)

    def run(kind, x, w, bias, options):
        if not (is_layout(x, cls) and is_layout(w, cls)) or x._qdata.ndim != 2:
            return NotImplemented
        is_linear = kind == "linear"
        if x.params.transposed or w.params.transposed == is_linear:
            if cls.format == "NVFP4":
                logger.debug("NVFP4 %s: unsupported transpose configuration, falling back to dequantize", kind)
            return NotImplemented
        try:
            result = project(x, w, bias, options.get("out_dtype", x.dtype))
        except (RuntimeError, TypeError) as exc:
            what = "scaled_mm" if is_linear and cls.format == "NVFP4" else kind
            suffix = ", falling back to dequantization" if cls.format == "NVFP4" else ""
            logger.warning("%s %s failed: %s%s", cls.format, what, exc, suffix)
            return NotImplemented
        return result[:x.shape[0], :w.shape[0 if is_linear else 1]]
    register_matmul(cls, run, ops)
