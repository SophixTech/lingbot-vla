"""Control FSDP2 gradient communication during microbatch accumulation."""
from contextlib import contextmanager


@contextmanager
def gradient_sync_for_microbatch(fsdp_model, is_last, *, defer_sync=True, keep_weights=False):
    """Defer reduction for a non-final backward and always restore it."""
    if is_last:
        yield
        return
    if defer_sync:
        fsdp_model.set_requires_gradient_sync(False)
    try:
        if keep_weights:
            fsdp_model.set_reshard_after_backward(False)
        yield
    finally:
        if keep_weights:
            fsdp_model.set_reshard_after_backward(True)
        if defer_sync:
            fsdp_model.set_requires_gradient_sync(True)
