"""Control FSDP2 gradient communication during microbatch accumulation."""
from contextlib import contextmanager


@contextmanager
def gradient_sync_for_microbatch(fsdp_model, is_last):
    """Defer reduction for a non-final backward and always restore it."""
    if is_last:
        yield
        return
    fsdp_model.set_requires_gradient_sync(False)
    try:
        yield
    finally:
        fsdp_model.set_requires_gradient_sync(True)
