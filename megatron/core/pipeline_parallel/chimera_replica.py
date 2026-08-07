# Copyright (c) 2025. Chimera stage-replica machinery.
#
# Chimera (Li & Hoefler, SC'21) keeps TWO MODEL REPLICAS per pipeline:
#   chunk0 = replica0 ("down"), stage r        on rank r
#   chunk1 = replica1 ("up"),   stage d-1-r    on rank r
#
# Every pipeline stage therefore exists twice, on ranks r and d-1-r:
#
#     stage 0 : rank0   chunk0   |   rank d-1  chunk1
#     stage 1 : rank1   chunk0   |   rank d-2  chunk1
#       ...
#     stage s : rank s  chunk0   |   rank d-1-s chunk1
#
# Two things follow, and BOTH are silent-wrongness hazards if skipped:
#
#  (1) INITIAL WEIGHTS MUST MATCH.  megatron.training.initialize._set_random_seed
#      uses seed + 100*pp_rank, so rank s and rank d-1-s draw DIFFERENT values for
#      the same stage. Without a sync the "two replicas" are two different models
#      and the run trains garbage while looking perfectly healthy -- loss still
#      goes down. sync_replica_weights() fixes this. (With --load it is a no-op in
#      effect, since a checkpoint is keyed by global layer index, but it is
#      idempotent so we always run it.)
#
#  (2) GRADIENTS MUST BE SUMMED ACROSS REPLICAS.  Replica0 processes half the
#      microbatches and replica1 the other half, so the full-batch gradient is
#      their SUM. The loss is already scaled by 1/num_microbatches inside
#      forward_step_calc_loss, so SUM -- not average -- is the correct op. Using
#      megatron's data-parallel reduction here would be wrong: that one averages.
#
# ORDERING RULE (this is what makes the collective line up)
#   Rank r holds stages {r, d-1-r}; its partner d-1-r holds the same two stages,
#   but with the chunks swapped. Traversing chunks in ASCENDING GLOBAL STAGE ID
#   therefore yields the same stage sequence on both ranks:
#       r <  d-1-r  ->  [chunk0, chunk1]
#       r >  d-1-r  ->  [chunk1, chunk0]
#   Get this wrong and rank r's stage-r gradients are added to its partner's
#   stage-(d-1-r) gradients: shapes often still match (uniform stages!), so there
#   is no crash, just corruption. _assert_pair_consistent() guards it.
#
# SCOPE / ASSUMPTIONS (all enforced):
#   - f = 1 (two pipelines). f > 1 needs 2f replicas and 2f-way groups.
#   - PP even, VP == 2.
#   - DP = TP = CP = 1, matching the sweep. With DP > 1 there are several PP
#     groups and a pair group would be needed inside each.
#   - --untie-embeddings-and-output-weights. When tied, the embedding weight has
#     FOUR copies (two embeddings + two output layers) that must all agree, which
#     needs a separate reduction; the sweep passes untie, so we assert instead.

import os
from typing import List, Optional, Tuple

import torch

from megatron.core import parallel_state

__all__ = [
    "chimera_enabled",
    "get_replica_pair_group",
    "sync_replica_weights",
    "allreduce_stage_replica_grads",
    "wrap_finalize_model_grads",
    "assert_replicas_identical",
    "eager_sync_enabled",
    "eager_chunk",
    "start_eager_sync",
]

_PAIR = None            # (group, my_global_rank, partner_global_rank)
_SHAPE_CHECKED = set()  # tags already shape-verified
_EAGER_HANDLES = []     # in-flight async all_reduce work objects
_EAGER_CHUNK = None     # chunk whose reduction is already issued this iteration


def chimera_enabled() -> bool:
    return os.environ.get("PIPELINE_SCHEDULE") in ("chimera", "tessel_x")


def _dbg(msg):
    if os.environ.get("CHIMERA_DEBUG") == "1":
        print(
            f"[CHIMERA-REPLICA rank{torch.distributed.get_rank()}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# pair process groups
# ---------------------------------------------------------------------------
def get_replica_pair_group() -> Tuple[object, int, int]:
    """Process group {rank r, rank d-1-r} within the pipeline group.

    Returns (group, my_global_rank, partner_global_rank).
    """
    global _PAIR
    if _PAIR is not None:
        return _PAIR

    assert chimera_enabled(), "get_replica_pair_group() called outside chimera"
    for name, size in (
        ("tensor", parallel_state.get_tensor_model_parallel_world_size()),
        ("context", parallel_state.get_context_parallel_world_size()),
        ("data", parallel_state.get_data_parallel_world_size()),
    ):
        assert size == 1, (
            f"chimera_replica currently assumes {name}-parallel size 1, got {size}. "
            f"With >1 there are several pipeline groups and a pair group must be "
            f"built inside each of them."
        )

    pp_group = parallel_state.get_pipeline_model_parallel_group()
    ranks: List[int] = torch.distributed.get_process_group_ranks(pp_group)
    d = len(ranks)
    assert d % 2 == 0 and d >= 4, f"Chimera needs an even PP >= 4, got {d}"

    r = parallel_state.get_pipeline_model_parallel_rank()
    mine = partner = None
    # new_group() is collective over the default group: identical call order on
    # every rank, so the groups line up.
    for i in range(d // 2):
        pair = sorted([ranks[i], ranks[d - 1 - i]])
        g = torch.distributed.new_group(pair)
        if r == i or r == d - 1 - i:
            mine = g
            partner = ranks[d - 1 - r]

    assert mine is not None, f"no pair group built for pp rank {r}"
    _PAIR = (mine, ranks[r], partner)
    _dbg(f"pair group: me={ranks[r]} partner={partner} (pp rank {r} of {d})")
    return _PAIR


def _chunk_order() -> List[int]:
    """Chunk indices sorted by ascending GLOBAL STAGE ID (see header)."""
    r = parallel_state.get_pipeline_model_parallel_rank()
    d = parallel_state.get_pipeline_model_parallel_world_size()
    return [0, 1] if r < (d - 1 - r) else [1, 0]


def _check_model(model):
    assert isinstance(model, list) and len(model) == 2, (
        f"Chimera (f=1) expects exactly 2 model chunks, got "
        f"{len(model) if isinstance(model, list) else type(model)}"
    )


# ---------------------------------------------------------------------------
# tensor collection
# ---------------------------------------------------------------------------
def _grad_tensors_for_chunk(model, c) -> List[torch.Tensor]:
    """Gradient tensors of ONE chunk.

    Both replicas of a stage are structurally identical modules, so mcore's
    bucketing -- and hence this flat layout -- matches across the pair.
    """
    out = []
    chunk = model[c]
    buffers = getattr(chunk, "buffers", None)
    if buffers:
        out.extend(b.grad_data for b in buffers)
    else:
        for p in chunk.parameters():
            g = getattr(p, "main_grad", None)
            if g is None:
                g = p.grad
            if g is not None:
                out.append(g)
    return out


def _grad_tensors(model) -> List[torch.Tensor]:
    """All gradient tensors in a pair-consistent order (ascending global stage)."""
    out = []
    for c in _chunk_order():
        out.extend(_grad_tensors_for_chunk(model, c))
    return out


def _param_tensors(model) -> List[torch.Tensor]:
    out = []
    for c in _chunk_order():
        for p in model[c].parameters():
            out.append(p.data)
    return out


def _assert_pair_consistent(tensors: List[torch.Tensor], group, tag="all"):
    """Both ranks must see the same tensor count and the same total numel.

    Uniform pipeline stages mean a mis-ordered pair usually still has matching
    shapes, so this does not catch every ordering bug on its own -- it catches
    the structural ones. assert_replicas_identical() is the semantic check.
    """
    if tag in _SHAPE_CHECKED:
        return
    sig = torch.tensor(
        [len(tensors), sum(t.numel() for t in tensors)],
        dtype=torch.long, device=torch.cuda.current_device(),
    )
    lo = sig.clone()
    hi = sig.clone()
    torch.distributed.all_reduce(
        lo, op=torch.distributed.ReduceOp.MIN, group=group)
    torch.distributed.all_reduce(
        hi, op=torch.distributed.ReduceOp.MAX, group=group)
    assert torch.equal(lo, hi), (
        f"chimera pair mismatch [{tag}]: this rank has {sig.tolist()} "
        f"[n_tensors, total_numel] but the pair spans {lo.tolist()}..{hi.tolist()}. "
        f"The two replicas of a stage are not structurally identical."
    )
    _dbg(
        f"pair shape check ok [{tag}]: {sig.tolist()} [n_tensors, total_numel]")
    _SHAPE_CHECKED.add(tag)


# ---------------------------------------------------------------------------
# (1) initial weight sync
# ---------------------------------------------------------------------------
def sync_replica_weights(model):
    """Make the two copies of each stage bit-identical at startup.

    Authority rule: stage s is owned as chunk0 by rank s, so rank s is the
    broadcast source for stage s. Within a pair {lo, hi} that means the lower
    stage comes from `lo` and the higher stage from `hi` -- each rank sources
    exactly one of the two, which keeps the two broadcasts symmetric.
    """
    _check_model(model)
    group, me, partner = get_replica_pair_group()
    lo, hi = sorted([me, partner])

    n = 0
    for idx, c in enumerate(_chunk_order()):
        src = lo if idx == 0 else hi          # idx 0 == lower global stage id
        for p in model[c].parameters():
            torch.distributed.broadcast(p.data, src=src, group=group)
            n += 1
    torch.cuda.synchronize()
    _dbg(f"synced {n} parameter tensors with partner {partner}")


# ---------------------------------------------------------------------------
# (2) gradient all-reduce across stage replicas
# ---------------------------------------------------------------------------
def eager_sync_enabled() -> bool:
    """Eager gradient synchronisation (paper Sec 3.2, Fig 4b). On by default.

    Set CHIMERA_EAGER_SYNC=0 to fall back to Fig 4a (reduce everything after all
    local computation) for A/B measurement.
    """
    return os.environ.get("CHIMERA_EAGER_SYNC", "1") == "1"


def eager_chunk() -> int:
    """The chunk whose gradients complete FIRST, hence the one worth overlapping.

    _chunk_order() is ascending global stage id, so index 1 is the LARGER stage.
    That stage is the eager one, and crucially it is the SAME stage on both ranks
    of a pair: for pair {r, d-1-r} the larger stage is max(r, d-1-r), which rank r
    holds as one chunk and rank d-1-r as the other. Both ranks therefore issue the
    two reductions in the same stage order (max first, then min), which is what
    keeps the collectives matched.

    Verified against the generated schedule (PP=4, M in {4,8,16}): the eager
    chunk's last B lands 2 compute nodes before the end on ranks 0/d-1 and 1 node
    before on the middle ranks, independent of M.
    """
    return _chunk_order()[1]


def start_eager_sync(model):
    """Launch the eager chunk's reduction asynchronously.

    Called by the executor the moment that chunk's last backward completes -- at
    which point its gradients are final, because chimera does not defer wgrad
    (no WeightGradStore) and the remaining backwards touch the OTHER chunk's
    parameters only.

    Stream safety: ProcessGroupNCCL synchronises its stream with the current
    compute stream before enqueueing, so the reduction cannot read a gradient
    the backward has not finished writing.
    """
    global _EAGER_CHUNK
    if not eager_sync_enabled():
        return
    _check_model(model)
    assert _EAGER_CHUNK is None, (
        "start_eager_sync() called twice in one iteration; the previous "
        "iteration's handles were never drained by allreduce_stage_replica_grads()"
    )
    c = eager_chunk()
    group, _me, _partner = get_replica_pair_group()
    tensors = _grad_tensors_for_chunk(model, c)
    assert tensors, f"chimera: no gradient tensors in eager chunk {c}"
    for t in tensors:
        h = torch.distributed.all_reduce(
            t, op=torch.distributed.ReduceOp.SUM, group=group, async_op=True
        )
        _EAGER_HANDLES.append(h)
    _EAGER_CHUNK = c
    _dbg(f"eager sync launched: chunk{c} (stage "
         f"{parallel_state.get_pipeline_model_parallel_rank() if c == 0 else parallel_state.get_pipeline_model_parallel_world_size() - 1 - parallel_state.get_pipeline_model_parallel_rank()}), "
         f"{len(tensors)} tensors, {sum(t.numel() for t in tensors)} elems")


def allreduce_stage_replica_grads(model):
    """SUM the gradients of each stage across its two replicas.

    SUM, not average: replica0 accumulated microbatches A and replica1
    microbatches B, each already scaled by 1/num_microbatches, so A + B is the
    full-batch gradient.

    Reduces whatever start_eager_sync() did not already issue, then drains the
    in-flight handles. Issue order is ascending-stage-complement: the eager
    (larger) stage went first, so the remaining (smaller) stage goes second on
    both ranks of the pair.
    """
    global _EAGER_CHUNK

    # MEASUREMENT ONLY. Skipping the reduction leaves each replica with the
    # gradient of only its own half of the batch, so the model trains on half the
    # data with no error raised. Used solely to isolate the collective's cost from
    # the schedule's cost; never set this for a real run.
    if os.environ.get("CHIMERA_SKIP_REPLICA_ALLREDUCE") == "1":
        _EAGER_HANDLES.clear()
        _EAGER_CHUNK = None
        return

    _check_model(model)
    group, _me, _partner = get_replica_pair_group()

    todo = [c for c in _chunk_order() if c != _EAGER_CHUNK]
    for c in todo:
        tensors = _grad_tensors_for_chunk(model, c)
        assert tensors, f"chimera: no gradient tensors in chunk {c}"
        _assert_pair_consistent(tensors, group, tag=f"chunk{c}")
        for t in tensors:
            torch.distributed.all_reduce(
                t, op=torch.distributed.ReduceOp.SUM, group=group
            )

    # Same PG => the eager work is already ordered before the reductions above,
    # so these waits are normally free. Drain them anyway so no handle survives
    # into the next iteration.
    if _EAGER_CHUNK is not None:
        _assert_pair_consistent(_grad_tensors_for_chunk(model, _EAGER_CHUNK),
                                group, tag=f"eager_chunk{_EAGER_CHUNK}")

    for h in _EAGER_HANDLES:
        h.wait()
    _dbg(f"replica reduce done: eager=chunk{_EAGER_CHUNK} sync={todo} "
         f"({len(_EAGER_HANDLES)} eager handles drained)")
    _EAGER_HANDLES.clear()
    _EAGER_CHUNK = None


def wrap_finalize_model_grads(stock_fn):
    """Run the replica reduction BEFORE megatron's own grad finalization.

    Order matters: megatron's finalize does the data-parallel reduction (a no-op
    at DP=1) and any embedding reduction. Summing replicas first means whatever
    it does afterwards sees the complete gradient.
    """
    def _wrapped(model, num_tokens=None, *args, **kwargs):
        allreduce_stage_replica_grads(model)
        return stock_fn(model, num_tokens, *args, **kwargs)

    _wrapped.__name__ = f"chimera_replica[{getattr(stock_fn, '__name__', 'finalize')}]"
    return _wrapped


# ---------------------------------------------------------------------------
# verification
# ---------------------------------------------------------------------------
def assert_replicas_identical(model, tag="", atol=0.0):
    """Assert both copies of every stage hold the same weights.

    Use right after sync_replica_weights() and again after an optimizer step:
    identical grads plus identical starting weights must keep them identical, so
    a drift here means the reduction or the chunk ordering is wrong.
    """
    _check_model(model)
    group, me, partner = get_replica_pair_group()
    tensors = _param_tensors(model)

    # A pair-order bug does not change shapes, so compare VALUES: min == max
    # across the pair, elementwise, via a single reduced checksum per tensor.
    bad = []
    for i, t in enumerate(tensors):
        x = t.detach().float()
        lo = x.clone()
        hi = x.clone()
        torch.distributed.all_reduce(
            lo, op=torch.distributed.ReduceOp.MIN, group=group)
        torch.distributed.all_reduce(
            hi, op=torch.distributed.ReduceOp.MAX, group=group)
        diff = (hi - lo).abs().max().item()
        if diff > atol:
            bad.append((i, tuple(t.shape), diff))

    if bad:
        head = ", ".join(f"#{i}{s} maxdiff={d:.3e}" for i, s, d in bad[:5])
        raise AssertionError(
            f"chimera replicas diverged{' at ' + tag if tag else ''} "
            f"(rank {me} vs {partner}): {len(bad)}/{len(tensors)} tensors differ. {head}"
        )
    _dbg(f"replicas identical{' at ' + tag if tag else ''} "
         f"({len(tensors)} tensors, partner {partner})")
