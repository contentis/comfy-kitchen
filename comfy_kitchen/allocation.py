from contextlib import nullcontext

_allocator = nullcontext()


def set_allocation_context(context):
    global _allocator
    _allocator = nullcontext() if context is None else context


def allocation_context():
    return _allocator
