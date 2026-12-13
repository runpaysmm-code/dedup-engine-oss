"""Own one legacy matching namespace for one job, never a learned singleton."""
from contextlib import contextmanager


@contextmanager
def isolated_namespace(bindings):
    """Discard all namespace-owned references on success and failure.

    The caller may retain only final outputs, not functions or learned state.
    Shared immutable model weights and universal configuration are allowed.
    """
    namespace = dict(bindings)
    try:
        yield namespace
    finally:
        namespace.clear()
