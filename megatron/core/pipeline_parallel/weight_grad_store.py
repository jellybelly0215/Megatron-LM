from collections import deque


class WeightGradStore:
    """Chunk-aware deferred weight-gradient store (sail-sg flush-time keying).

    V-shape (ZB-V) runs two model chunks per rank, and a W action for chunk c must
    execute exactly the wgrad closures that the B action for chunk c deferred.

    KEYING RULE (matches sail-sg runtime): put() does NOT decide the chunk. All
    closures created during one backward land in a single staging cache; flush(chunk=c)
    then seals that whole cache into chunk c's FIFO. This is correct because every
    closure produced by a single B action belongs to that action's chunk. Deciding
    the chunk at put() time (e.g. by reading a global VP rank) is unreliable: the
    autograd engine may run a closure's creation when the global VP rank has already
    advanced to the next node, leaking a closure into the neighbouring chunk's queue
    and corrupting that weight's main_grad (gradient explosion).

    For single-chunk schedules (1F1B, ZB-H1/H2) everything flushes to chunk 0, so the
    behaviour is identical to the original single-queue store.
    """
    enabled = False
    _cache = []      # staging: closures from the in-flight backward (chunk-agnostic)
    _queue = {}      # chunk -> deque of (mb, [closures])  FIFO

    @classmethod
    def is_enabled(cls):
        return cls.enabled

    @classmethod
    def enable(cls):
        cls.enabled = True

    @classmethod
    def disable(cls):
        cls.enabled = False

    @classmethod
    def put(cls, fn):
        # Chunk is decided at flush time, not here.
        cls._cache.append(fn)

    @classmethod
    def flush(cls, mb=None, chunk=0):
        # Seal everything staged during this backward into THIS chunk's queue.
        cls._queue.setdefault(chunk, deque()).append((mb, cls._cache))
        cls._cache = []

    @classmethod
    def pop(cls, chunk=0):
        q = cls._queue.get(chunk)
        assert q, f"no deferred wgrad to pop for chunk={chunk}"
        mb, fns = q.popleft()
        for fn in fns:
            fn()
        return mb                      # trace용 mb 반환

    @classmethod
    def has_pending(cls, chunk=0):
        return len(cls._queue.get(chunk, ())) > 0

    @classmethod
    def pending_count(cls, chunk=0):
        return len(cls._queue.get(chunk, ()))

    @classmethod
    def assert_empty(cls):
        for c, q in cls._queue.items():
            assert not q, f"unpopped W queue (chunk={c}): {len(q)}"
        assert not cls._cache, f"uncommitted W cache: {len(cls._cache)}"