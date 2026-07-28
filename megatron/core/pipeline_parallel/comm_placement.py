# Copyright (c) 2025. RECV placement pass for comm-node-driven executors.
#
# ============================================================================
# PROBLEM
# ============================================================================
# insert_recv_nodes() places every RECV node As Soon As Possible: the insertion
# point is the first node whose completion_time >= the matching SEND's
# completion_time. That is the right choice IF the executor overlaps the
# transfer with compute.
#
# Our comm-node-driven executor does not. forward_backward_vshape_pipelining's
# do_recv() is:
#       h = batch_isend_irecv([P2POp(irecv, t, src, pg)])[0]
#       h.wait()                       # <-- immediately
# ProcessGroupNCCL's wait() makes the *compute* stream wait on the recv's end
# event, so an early RECV node stalls every kernel queued behind it. The early
# posting therefore buys no overlap at all and costs a stall: strictly worse.
#
# The two obvious fixes are both known-bad here:
#   (a) post early, wait at the consumer  -> the recv kernel spin-waits on the
#       GPU and starves compute of SMs. This is documented in the ZB-H1/H2
#       executor (_need_recv_f: "A recv posted early spins on the GPU ...
#       with 4 ranks all spinning, nothing advances").
#   (b) self-derive comm at the consumer (what the ZB-V executor does) -> works
#       for V-ZB by luck; for V-Min/V-Half the posting order stops matching the
#       peer's send order and the run hangs. That is exactly why the V-shape
#       path went comm-node-driven in the first place.
#
# ============================================================================
# THIS PASS
# ============================================================================
# Keep the SEND/RECV pairing and the *relative* order produced by the validated
# passes, but move each RECV down to immediately before the compute node that
# consumes it -- then re-run the stock validate_communication() to PROVE the
# resulting interleaving is still rendezvous-deadlock-free.
#
# That is the difference from (b): the placement is just-in-time, but it is
# proven rather than assumed.
#
# LIMITS OF THE PROOF. validate_communication() models comm as a rendezvous
# between fused comm groups and treats compute as free. It shows no circular
# wait between send/recv pairs. It does NOT model NCCL resource limits, SM
# contention, or the eager-threshold behaviour that caused the ZB-H2 deadlock.
# A smoke test on real hardware is still required.

from typing import List

from megatron.core.pipeline_parallel.zbv_schedule import (
    F,
    B,
    ScheduledNode,
    validate_communication,
)

__all__ = ["defer_recv_nodes"]


def defer_recv_nodes(
    local_order: List[List[ScheduledNode]], validate: bool = True
) -> List[List[ScheduledNode]]:
    """Move every RECV_* node to immediately before its consuming F/B node.

    Consumer of RECV_FORWARD (chunk c, mb m)  = F node with the same (c, m).
    Consumer of RECV_BACKWARD(chunk c, mb m)  = B node with the same (c, m).
    Both hold on this rank because a RECV only ever exists to feed a local
    compute node, and (chunk, microbatch) identifies it uniquely.

    SEND nodes are left where they are: they are non-blocking isends placed
    right after their producer, which is already just-in-time.
    """
    out = []
    for nodes in local_order:
        recvs, rest = [], []
        for n in nodes:
            (recvs if n.type.is_recv() else rest).append(n)

        pending = {}
        for n in recvs:
            key = (n.type.value.endswith("FORWARD"), n.chunk, n.microbatch)
            pending.setdefault(key, []).append(n)   # preserves relative order

        new_nodes = []
        for n in rest:
            if n.type in (F, B):
                key = (n.type == F, n.chunk, n.microbatch)
                new_nodes.extend(pending.pop(key, []))
            new_nodes.append(n)

        assert not pending, (
            f"RECV nodes with no consumer on stage {nodes[0].stage if nodes else '?'}: "
            f"{sorted(pending)}. Either the schedule emits a RECV for a compute "
            f"node that lives on another rank, or (chunk, microbatch) is not "
            f"unique within a rank."
        )
        assert len(new_nodes) == len(nodes)
        out.append(new_nodes)

    if validate:
        validate_communication(out)

    # Explicit confirmation. A placement mode that silently does not apply is
    # exactly the ZB-H2 `zb_h2` vs `zb_h2_exec` failure mode: no error, wrong
    # measurement. Always announce, on rank 0 only.
    import os as _os

    if _os.environ.get("PP_PLACEMENT_LOG", "1") == "1":
        try:
            import torch.distributed as _d

            quiet = _d.is_initialized() and _d.get_rank() != 0
        except Exception:
            quiet = False
        if not quiet:
            moved = sum(
                1
                for old, new in zip(local_order, out)
                for i, (a, b) in enumerate(zip(old, new))
                if a.get_key() != b.get_key()
            )
            print(
                f"[RECV-PLACEMENT] mode=lazy stages={len(out)} "
                f"nodes={sum(len(s) for s in out)} reordered={moved}",
                flush=True,
            )
    return out
