# PP schedule tracer. Kept in its own module so there is exactly ONE TRACE
# list and ONE atexit dump per process, even if schedules.py is imported via
# two different module paths (which would otherwise create duplicate _TRACE
# lists and make the atexit dump overwrite the populated file with an empty one).
import atexit
import json
import os

# Single per-process trace buffer.
TRACE = []


def trace(kind, mb, chunk):
    """Record a pipeline event (F/B/W/...) for the current PP rank."""
    if not os.environ.get('PP_TRACE'):
        return
    # Imported lazily to avoid import-time cycles with parallel_state.
    from megatron.core import parallel_state
    TRACE.append(
        (
            parallel_state.get_pipeline_model_parallel_rank(),
            kind,
            int(mb or 0),
            int(chunk or 0),
        )
    )


def _dump():
    if not os.environ.get('PP_TRACE'):
        return
    # Guard: never let an empty buffer clobber a populated dump. If duplicate
    # module loads ever sneak back in, the one with data wins.
    if not TRACE:
        return
    try:
        from megatron.core import parallel_state

        r = parallel_state.get_pipeline_model_parallel_rank()
    except Exception:
        r = int(os.environ.get('RANK', 0))
    path = os.environ.get('PP_TRACE_DIR', os.getcwd())
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, f"trace_rank{r}.json"), "w") as f:
        json.dump(TRACE, f)


atexit.register(_dump)