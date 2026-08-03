# Copyright (c) 2025. BitPipe stage-replica machinery.
#
# COPIED FROM chimera_replica.py AND MODIFIED. Deliberately a copy, not a shared
# generalisation: chimera's 150 measured cells must stay byte-reproducible, so
# its file is not touched. The geometry is imported from bitpipe_schedule so the
# stage table still exists in exactly one place.
#
# WHAT CHANGED vs chimera_replica.py
#   1. 4 chunks, not 2                     -> _check_model, _chunk_order
#   2. broadcast authority rule            -> "the rank holding it as a DOWN
#                                             chunk is the source" (chimera used
#                                             a lo/hi index rule that only works
#                                             for 2 chunks)
#   3. eager sync is PER CHUNK, up to 3    -> _EAGER_CHUNKS is a set, not an int
#   4. a pre-flight check that the pair agrees on the eager ISSUE ORDER, which
#      chimera could argue by hand (2 chunks) but BitPipe cannot (4 chunks, and
#      the completion order is not the ascending-stage order)
#
# WHAT DID NOT CHANGE (and why it does not need to)
#   BitPipe's layout gives worker r the stages {r, 2p-1-r} (down) and
#   {p-1-r, p+r} (up). Worker p-1-r holds the SAME four global stages with the
#   replicas swapped, so the pair group is {r, p-1-r} -- identical to chimera.
#   Verified in verify_bitpipe_layout.py (`coverage x2` + partner stage order).
#
# ============================================================================
# TWO SILENT-WRONGNESS HAZARDS, both inherited from chimera
# ============================================================================
#  (1) INITIAL WEIGHTS MUST MATCH. megatron.training.initialize._set_random_seed
#      uses seed + 100*pp_rank, so the two copies of a stage draw DIFFERENT
#      values. Without a sync the "two replicas" are two different models and the
#      run trains garbage while looking perfectly healthy -- the loss still goes
#      down. sync_replica_weights() fixes this.
#
#  (2) GRADIENTS MUST BE SUMMED ACROSS REPLICAS. The down pipeline processes half
#      the microbatches and the up pipeline the other half, so the full-batch
#      gradient is their SUM. The loss is already scaled by 1/num_microbatches
#      inside forward_step_calc_loss, so SUM -- not average -- is correct. Using
#      megatron's data-parallel reduction here would be wrong: that one averages.
#
# ORDERING RULE (this is what makes the collectives line up)
#   Worker r and worker p-1-r hold the same four global stages. Traversing chunks
#   in ASCENDING GLOBAL STAGE ID therefore yields the same stage sequence on both
#   (chunk_order() in bitpipe_schedule; verified for PP in {4,6,8}). Get it wrong
#   and worker r's stage-r gradient is summed into its partner's stage-(p-1-r)
#   gradient: shapes still match, because the stages are uniform, so there is no
#   crash -- only corruption. _assert_pair_consistent() catches the structural
#   half; assert_replicas_identical() is the semantic check.
#
# SCOPE / ASSUMPTIONS (all enforced)
#   - two pipelines (f = 1). More would need 2f replicas and 2f-way groups.
#   - PP even >= 4, VP == 4.
#   - DP = TP = CP = 1, matching the sweep. With DP > 1 there are several PP
#     groups and a pair group would be needed inside each.
#   - --untie-embeddings-and-output-weights. NOTE this differs from chimera's
#     reasoning: in BitPipe a replica's embedding AND its output layer are on the
#     SAME rank (both ends of the V), so a tied weight has TWO copies per replica
#     on one device plus two more on the partner. Still four, still needs its own
#     reduction, so we still assert untie.

import os
from typing import List, Optional, Set, Tuple

import torch

from megatron.core import parallel_state
from megatron.core.pipeline_parallel.bitpipe_schedule import (
    C_DOWN0,
    C_DOWN1,
    C_UP0,
    C_UP1,
    N_CHUNKS,
    chunk_order as _bp_chunk_order,
    replica_of,
    stage_of,
)

__all__ = [
    "bitpipe_enabled",
    "get_replica_pair_group",
    "sync_replica_weights",
    "allreduce_stage_replica_grads",
    "wrap_finalize_model_grads",
    "assert_replicas_identical",
    "eager_sync_enabled",
    "eager_stage_order",
    "preflight_check",
    "start_eager_sync_chunk",
]

_PAIR = None                    # (group, my_global_rank, partner_global_rank)
_SHAPE_CHECKED = set()          # tags already shape-verified
_EAGER_HANDLES = []             # in-flight async all_reduce work objects
_EAGER_CHUNKS: Set[int] = set()  # chunks whose reduction is already issued
_PREFLIGHT_M: Optional[int] = None   # M the preflight was run for


def bitpipe_enabled() -> bool:
    return os.environ.get("PIPELINE_SCHEDULE") == "bitpipe"


def _dbg(msg):
    if os.environ.get("BITPIPE_DEBUG") == "1":
        print(f"[BITPIPE-REPLICA rank{torch.distributed.get_rank()}] {msg}",
              flush=True)


def _pr():
    return (parallel_state.get_pipeline_model_parallel_rank(),
            parallel_state.get_pipeline_model_parallel_world_size())


# ---------------------------------------------------------------------------
# pair process group
# ---------------------------------------------------------------------------
def get_replica_pair_group() -> Tuple[object, int, int]:
    """Process group {rank r, rank p-1-r} within the pipeline group.

    Returns (group, my_global_rank, partner_global_rank).
    """
    global _PAIR
    if _PAIR is not None:
        return _PAIR

    assert bitpipe_enabled(), "get_replica_pair_group() called outside bitpipe"
    for name, size in (
        ("tensor", parallel_state.get_tensor_model_parallel_world_size()),
        ("context", parallel_state.get_context_parallel_world_size()),
        ("data", parallel_state.get_data_parallel_world_size()),
    ):
        assert size == 1, (
            f"bitpipe_replica currently assumes {name}-parallel size 1, got "
            f"{size}. With >1 there are several pipeline groups and a pair group "
            f"must be built inside each of them."
        )

    pp_group = parallel_state.get_pipeline_model_parallel_group()
    ranks: List[int] = torch.distributed.get_process_group_ranks(pp_group)
    p = len(ranks)
    assert p % 2 == 0 and p >= 4, f"BitPipe needs an even PP >= 4, got {p}"

    r = parallel_state.get_pipeline_model_parallel_rank()
    mine = partner = None
    # new_group() is collective over the default group: identical call order on
    # every rank, so the groups line up.
    for i in range(p // 2):
        pair = sorted([ranks[i], ranks[p - 1 - i]])
        g = torch.distributed.new_group(pair)
        if r == i or r == p - 1 - i:
            mine = g
            partner = ranks[p - 1 - r]

    assert mine is not None, f"no pair group built for pp rank {r}"
    _PAIR = (mine, ranks[r], partner)
    _dbg(f"pair group: me={ranks[r]} partner={partner} (pp rank {r} of {p})")
    return _PAIR


def _chunk_order() -> List[int]:
    """Chunk indices sorted by ascending GLOBAL STAGE ID (see header).

    Delegates to bitpipe_schedule.chunk_order so the stage table is not written
    twice. For PP=4 this is [c0, c2, c3, c1] on ranks 0..1 and [c2, c0, c1, c3]
    on ranks 2..3 -- both yielding the stage sequence [r, p-1-r, p+r, 2p-1-r].
    """
    r, p = _pr()
    return _bp_chunk_order(p, r)


def _check_model(model):
    assert isinstance(model, list) and len(model) == N_CHUNKS, (
        f"BitPipe expects exactly {N_CHUNKS} model chunks (2 replicas x 2 V "
        f"chunks), got {len(model) if isinstance(model, list) else type(model)}. "
        f"Pass --num-virtual-stages-per-pipeline-rank 4."
    )


# ---------------------------------------------------------------------------
# tensor collection
# ---------------------------------------------------------------------------
def _grad_tensors_for_chunk(model, c) -> List[torch.Tensor]:
    """Gradient tensors of ONE chunk.

    Both copies of a stage are structurally identical modules, so mcore's
    bucketing -- and hence this flat layout -- matches across the pair.
    """
    out = []
    chunk = model[c]
    buffers = getattr(chunk, "buffers", None)
    if buffers:
        out.extend(b.grad_data for b in buffers)
    else:
        for prm in chunk.parameters():
            g = getattr(prm, "main_grad", None)
            if g is None:
                g = prm.grad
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
        for prm in model[c].parameters():
            out.append(prm.data)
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
    lo, hi = sig.clone(), sig.clone()
    torch.distributed.all_reduce(
        lo, op=torch.distributed.ReduceOp.MIN, group=group)
    torch.distributed.all_reduce(
        hi, op=torch.distributed.ReduceOp.MAX, group=group)
    assert torch.equal(lo, hi), (
        f"bitpipe pair mismatch [{tag}]: this rank has {sig.tolist()} "
        f"[n_tensors, total_numel] but the pair spans {lo.tolist()}..{hi.tolist()}. "
        f"The two copies of a stage are not structurally identical."
    )
    _dbg(
        f"pair shape check ok [{tag}]: {sig.tolist()} [n_tensors, total_numel]")
    _SHAPE_CHECKED.add(tag)


# ---------------------------------------------------------------------------
# (1) initial weight sync
# ---------------------------------------------------------------------------
def sync_replica_weights(model):
    """Make the two copies of each stage bit-identical at startup.

    AUTHORITY RULE (generalised from chimera's 2-chunk lo/hi rule):
        the source for a stage is the rank that holds it in a DOWN chunk.
    On rank r the down chunks are c0 (stage r) and c1 (stage 2p-1-r), so rank r
    sources exactly those two; the other two stages (p-1-r, p+r) come from the
    partner, which holds them as ITS c0 / c1. Each rank sources exactly half --
    symmetric, and both ranks compute the same src for the same stage, because
    replica_of() is opposite on the two sides.

    Iterating _chunk_order() makes both ranks walk the four stages in the same
    order, which is what keeps the broadcasts matched.
    """
    _check_model(model)
    if os.environ.get("BITPIPE_SKIP_INIT_SYNC") == "1":
        # NEGATIVE CONTROL ONLY. Skipping this leaves the two "replicas" as two
        # different models; the loss still goes down. Used solely to confirm
        # assert_replicas_identical() actually fires. Never set for a real run.
        _dbg("init sync SKIPPED (BITPIPE_SKIP_INIT_SYNC=1) -- negative control")
        return

    group, me, partner = get_replica_pair_group()
    r, p = _pr()

    n = 0
    for c in _chunk_order():
        src = me if replica_of(c) == 0 else partner
        for prm in model[c].parameters():
            torch.distributed.broadcast(prm.data, src=src, group=group)
            n += 1
        _dbg(f"  chunk c{c} (stage {stage_of(p, r, c)}) <- src rank {src}")
    torch.cuda.synchronize()
    _dbg(f"synced {n} parameter tensors with partner {partner}")


# ---------------------------------------------------------------------------
# (2) eager gradient synchronisation (paper Sec 3.2 / Fig 5b)
# ---------------------------------------------------------------------------
def eager_sync_enabled() -> bool:
    """On by default. BITPIPE_EAGER_SYNC=0 falls back to reduce-everything-at-the-
    end (paper Fig 5a) for A/B measurement.

    EXPECTATION MANAGEMENT, measured from the generated schedule: the window a
    chunk's reduction can overlap is the number of compute nodes after that
    chunk's last backward, and that is O(PP) and INDEPENDENT OF M --
        PP=4: [6, 5, 5, 6]   PP=6: [9, 8, 7, 7, 8, 9]
        PP=8: [12, 11, 10, 9, 9, 10, 11, 12]
    out of 4M compute nodes per rank. The schedule is dense, so bubbles live
    only in the ramp and everything else finishes near the end; that is
    structural, not a scheduling choice. On a box where the pair all-reduce costs
    158-221 ms (measured for chimera over TCP) this can hide only a few percent.
    The paper's +4% ablation was on 8xA800 with NVLink, where the collective is
    cheap and the tail is relatively large. Implemented anyway: it is one of the
    paper's two contributions, and the A/B is the finding.
    """
    return os.environ.get("BITPIPE_EAGER_SYNC", "1") == "1"


def eager_stage_order(m: int) -> List[int]:
    """Global stage ids in the order this rank will finish their backwards.

    Derived from the generated schedule -- the same object the executor runs --
    so it cannot drift from reality. Used by preflight_check().
    """
    from megatron.core.pipeline_parallel.bitpipe_schedule import (
        build_bitpipe_schedule)
    from megatron.core.pipeline_parallel.zbv_schedule import B

    r, p = _pr()
    nodes = build_bitpipe_schedule(p, m)[r]
    last = {}
    for i, n in enumerate(nodes):
        if n.type is B:
            last[n.chunk] = i
    assert len(last) == N_CHUNKS, (
        f"bitpipe: rank {r} has backwards for only {sorted(last)} of "
        f"{N_CHUNKS} chunks")
    return [stage_of(p, r, c) for c in sorted(last, key=last.get)]


def preflight_check(m: int):
    """Assert the pair agrees on the eager ISSUE ORDER, before issuing anything.

    NCCL requires collectives on a communicator to be issued in the same order on
    every member. With 2 chunks chimera could argue this by hand: the larger
    stage finishes first on both ranks, full stop. With 4 chunks the completion
    order is NOT the ascending-stage order (PP=4 rank0: stages [7, 4, 3, 0]), so
    the argument has to be checked rather than asserted.

    A mismatch here would either corrupt the reduction or hang, and a post-hoc
    check after a hang is worthless -- hence PRE-flight, before the first
    backward. One tiny collective per run.
    """
    global _PREFLIGHT_M
    # Keyed on m, not a bool: --rampup-batch-size changes num_microbatches between
    # iterations, which changes the schedule and therefore the completion order.
    # A one-shot bool would validate the first M and then silently let a later M
    # issue collectives in an unchecked order.
    if _PREFLIGHT_M == m:
        return
    group, _me, partner = get_replica_pair_group()
    order = eager_stage_order(m)
    t = torch.tensor(order, dtype=torch.long,
                     device=torch.cuda.current_device())
    lo, hi = t.clone(), t.clone()
    torch.distributed.all_reduce(
        lo, op=torch.distributed.ReduceOp.MIN, group=group)
    torch.distributed.all_reduce(
        hi, op=torch.distributed.ReduceOp.MAX, group=group)
    assert torch.equal(lo, hi), (
        f"bitpipe: this rank will issue replica reductions in stage order "
        f"{order}, but the pair spans {lo.tolist()}..{hi.tolist()}. The two ranks "
        f"disagree, so the collectives would mismatch. Either the schedule is "
        f"not mirror-symmetric or chunk_order/stage_of is wrong -- run "
        f"verify_bitpipe_passes.py."
    )
    _PREFLIGHT_M = m
    _dbg(
        f"preflight ok: eager stage order {order} agrees with partner {partner}")


def start_eager_sync_chunk(model, c: int):
    """Launch ONE chunk's reduction asynchronously.

    The executor calls this the moment that chunk's last backward completes, at
    which point its gradients are final: BitPipe does not defer wgrad (no W
    nodes, no WeightGradStore) and the remaining backwards touch other chunks'
    parameters only.

    Up to N_CHUNKS-1 chunks get issued here; the one whose last backward IS the
    final node gets issued too, which is harmless (it becomes issue-then-wait).
    chimera issued exactly one and hard-coded which; here it falls out of the
    schedule, so no table is needed.

    Stream safety: ProcessGroupNCCL synchronises its stream with the current
    compute stream before enqueueing, so the reduction cannot read a gradient the
    backward has not finished writing.
    """
    if not eager_sync_enabled():
        return
    _check_model(model)
    assert _PREFLIGHT_M is not None, (
        "start_eager_sync_chunk() before preflight_check(); the executor must "
        "call preflight_check(num_microbatches) before the first backward")
    assert c not in _EAGER_CHUNKS, (
        f"chunk {c} reduction issued twice in one iteration -- the previous "
        f"iteration's handles were never drained by "
        f"allreduce_stage_replica_grads()")
    r, p = _pr()
    group, _me, _partner = get_replica_pair_group()
    tensors = _grad_tensors_for_chunk(model, c)
    assert tensors, f"bitpipe: no gradient tensors in chunk {c}"
    for t in tensors:
        h = torch.distributed.all_reduce(
            t, op=torch.distributed.ReduceOp.SUM, group=group, async_op=True
        )
        _EAGER_HANDLES.append(h)
    _EAGER_CHUNKS.add(c)
    _dbg(f"eager sync launched: c{c} (stage {stage_of(p, r, c)}), "
         f"{len(tensors)} tensors, {sum(t.numel() for t in tensors)} elems")


# ---------------------------------------------------------------------------
# (3) gradient all-reduce across stage replicas
# ---------------------------------------------------------------------------
def allreduce_stage_replica_grads(model):
    """SUM the gradients of each stage across its two replicas.

    SUM, not average: the down pipeline accumulated microbatches A and the up
    pipeline microbatches B, each already scaled by 1/num_microbatches, so
    A + B is the full-batch gradient.

    Reduces whatever start_eager_sync_chunk() did not already issue -- in
    ascending stage order, which is identical on both ranks -- then drains the
    in-flight handles.
    """
    global _EAGER_CHUNKS

    # MEASUREMENT ONLY. Skipping the reduction leaves each replica with the
    # gradient of only its own half of the batch, so the model trains on half the
    # data with no error raised. Used solely to isolate the collective's cost from
    # the schedule's cost; never set this for a real run.
    if os.environ.get("BITPIPE_SKIP_REPLICA_ALLREDUCE") == "1":
        _EAGER_HANDLES.clear()
        _EAGER_CHUNKS = set()
        return

    _check_model(model)
    group, _me, _partner = get_replica_pair_group()
    r, p = _pr()

    todo = [c for c in _chunk_order() if c not in _EAGER_CHUNKS]
    for c in todo:
        tensors = _grad_tensors_for_chunk(model, c)
        assert tensors, f"bitpipe: no gradient tensors in chunk {c}"
        _assert_pair_consistent(
            tensors, group, tag=f"stage{stage_of(p, r, c)}")
        for t in tensors:
            torch.distributed.all_reduce(
                t, op=torch.distributed.ReduceOp.SUM, group=group)

    # Shape-check the eagerly-issued chunks.
    #
    # MUST walk _chunk_order() (ascending global stage), NOT sorted(_EAGER_CHUNKS)
    # (ascending local chunk index). _assert_pair_consistent is a collective: the
    # k-th call on this rank matches the k-th call on the partner. Local chunk
    # index k is a DIFFERENT stage on the two ranks -- the pair swaps c0<->c2 and
    # c1<->c3 -- so index order compares rank r's stage r against its partner's
    # stage p-1-r. Observed as:
    #     pair mismatch [eager_chunk0]: [1, 46507776] vs [1, 7087872]
    # i.e. rank0's embedding chunk (stage 0) against rank3's plain middle chunk
    # (stage 3). The non-eager loop above never hit this because it already walked
    # _chunk_order().
    #
    # The tag is stage-based for the same reason: _SHAPE_CHECKED memoises by tag,
    # and chunk-based tags make the two ranks memoise different keys. That happens
    # to stay symmetric today, but a rank skipping a collective its partner still
    # issues is a hang, so do not rely on it.
    for c in _chunk_order():
        if c in _EAGER_CHUNKS:
            _assert_pair_consistent(_grad_tensors_for_chunk(model, c),
                                    group, tag=f"stage{stage_of(p, r, c)}")
    for h in _EAGER_HANDLES:
        h.wait()
    _dbg(f"replica reduce done: eager={sorted(_EAGER_CHUNKS)} sync={todo} "
         f"({len(_EAGER_HANDLES)} eager handles drained)")
    _EAGER_HANDLES.clear()
    _EAGER_CHUNKS = set()


def wrap_finalize_model_grads(stock_fn):
    """Run the replica reduction BEFORE megatron's own grad finalization.

    Order matters: megatron's finalize does the data-parallel reduction (a no-op
    at DP=1) and any embedding reduction. Summing replicas first means whatever
    it does afterwards sees the complete gradient.
    """
    def _wrapped(model, num_tokens=None, *args, **kwargs):
        allreduce_stage_replica_grads(model)
        return stock_fn(model, num_tokens, *args, **kwargs)

    _wrapped.__name__ = f"bitpipe_replica[{getattr(stock_fn, '__name__', 'finalize')}]"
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
    # across the pair, elementwise.
    bad = []
    for i, t in enumerate(tensors):
        x = t.detach().float()
        lo, hi = x.clone(), x.clone()
        torch.distributed.all_reduce(lo, op=torch.distributed.ReduceOp.MIN,
                                     group=group)
        torch.distributed.all_reduce(hi, op=torch.distributed.ReduceOp.MAX,
                                     group=group)
        diff = (hi - lo).abs().max().item()
        if diff > atol:
            bad.append((i, tuple(t.shape), diff))

    if bad:
        head = ", ".join(f"#{i}{s} maxdiff={d:.3e}" for i, s, d in bad[:5])
        r, p = _pr()
        raise AssertionError(
            f"bitpipe replicas diverged{' at ' + tag if tag else ''} "
            f"(rank {me}, pp {r}/{p}, partner {partner}): "
            f"{len(bad)}/{len(tensors)} tensors differ -- {head}. "
            f"Chunk traversal order was {_chunk_order()} "
            f"(stages {[stage_of(p, r, c) for c in _chunk_order()]})."
        )
    _dbg(f"replicas identical{' at ' + tag if tag else ''}: "
         f"{len(tensors)} tensors")
