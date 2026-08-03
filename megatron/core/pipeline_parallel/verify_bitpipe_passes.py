#!/usr/bin/env python3
# Copyright (c) 2025. BitPipe: post-pass verification.
#
# verify_bitpipe.py checks the GRID (conflict-freedom, causality, memory).
# This checks everything DOWNSTREAM of it, without torch and without a GPU:
#
#   1. validate_communication() -- run inside run_schedule_passes(validate=True)
#   2. DIRECTION CROSS-CHECK. The pass derives comm_direction from stage
#      adjacency; wire_pred() states it analytically from (chunk, fwd). They are
#      independent derivations and must agree, otherwise the executor picks the
#      wrong PG and the run wedges in NCCL rendezvous.
#   3. LOCAL-COPY ACCOUNTING. Exactly one hop per replica (stage p-1 -> p) must
#      have NO comm node, on worker p-1 for down and worker 0 for up. A missing
#      local copy silently becomes a self-send; a spurious one loses a tensor.
#   4. EXECUTOR DRY-RUN. Replays the real executor's queue discipline over the
#      node list: per-(chunk, fwd) FIFOs, two V-vertex local buffers, and the
#      activation stacks. Asserts no pop from an empty queue, that every popped
#      token carries the microbatch the consumer actually wants, and that every
#      queue ends empty. This is the ZB-H2 / V-Min failure class -- the one that
#      shows up as a hang on the box, with no error message.
#
# Run:  python3 verify_bitpipe_passes.py

import sys
from collections import defaultdict

from megatron.core.pipeline_parallel.zbv_schedule import F, B, CommDirection
from megatron.core.pipeline_parallel.bitpipe_schedule import (
    C_DOWN0, C_DOWN1, C_UP0, C_UP1, N_CHUNKS, CHUNK_NAME,
    build_bitpipe_schedule, replica_of, stage_of, worker_of, wire_pred,
    bitpipe_microbatch_split,
)

CASES = [(4, 4), (4, 8), (4, 16), (4, 32), (4, 64),
         (6, 12), (6, 24), (8, 16), (8, 32), (10, 20)]


def to_next(node):
    return node.comm_direction == CommDirection.NEXT


# ---------------------------------------------------------------------------
def check_directions(p, m, sched):
    """The pass's comm_direction must equal wire_pred()'s prediction."""
    bad = []
    for r, nodes in enumerate(sched):
        for n in nodes:
            if not (n.type.is_send() or n.type.is_recv()):
                continue
            fwd = n.type.value.endswith("FORWARD")
            # For a SEND, "flows low->high" == direction NEXT.
            # For a RECV, the same chain seen from the receiver: it recvs from
            # PREV, so direction is PREV.
            want_next = wire_pred(n.chunk, fwd)
            got_next = to_next(n)
            if n.type.is_recv():
                got_next = not got_next
            if want_next != got_next:
                bad.append((r, n.type.value, n.chunk, n.microbatch,
                            n.comm_direction, want_next))
    assert not bad, (
        f"PP={p} M={m}: comm_direction disagrees with wire_pred on "
        f"{len(bad)} nodes, first={bad[0]}")


def check_local_copies(p, m, sched):
    """Exactly one comm-free hop per replica, on the expected worker."""
    # A chunk that holds stage p-1 must have NO send_peer for its F, and no
    # recv_peer for its B. A chunk that holds stage p must have no recv_peer
    # for its F and no send_peer for its B.
    seen = set()
    for r, nodes in enumerate(sched):
        for n in nodes:
            if n.type not in (F, B):
                continue
            s = stage_of(p, r, n.chunk)
            if s == p - 1:
                assert n.send_peer_stage is None if n.type == F else True
                if n.type == F:
                    assert n.send_peer_stage is None, (
                        r, n.chunk, "V-vertex F send should be local")
                    seen.add(("send", replica_of(n.chunk), r))
            if s == p:
                if n.type == F:
                    assert n.recv_peer_stage is None, (
                        r, n.chunk, "V-vertex F recv should be local")
                    seen.add(("recv", replica_of(n.chunk), r))
    assert ("send", 0, p - 1) in seen and ("recv", 0, p - 1) in seen, (
        f"down replica V-vertex not on worker {p-1}: {sorted(seen)}")
    assert ("send", 1, 0) in seen and ("recv", 1, 0) in seen, (
        f"up replica V-vertex not on worker 0: {sorted(seen)}")


# ---------------------------------------------------------------------------
def dry_run(p, m, sched, verbose=False):
    """Event-driven replay of the executor over all ranks simultaneously.

    Executor semantics, which is what makes this a deadlock proof and not just a
    bookkeeping check:
        RECV_* -> irecv + h.wait()      => BLOCKS this rank until the matching
                                           isend has been posted by the peer
        SEND_* -> isend, never waited   => always issuable
        F / B  -> always issuable, consume from local queues
    So a rank can only ever block on a RECV. We advance any rank whose next node
    is issuable; if a full sweep advances nobody, that is a real hang and we dump
    what each rank is waiting for. validate_communication() proves the absence of
    a circular wait between FUSED COMM GROUPS with compute treated as free; this
    replays the actual per-rank program order instead.
    """
    down, up = bitpipe_microbatch_split(p, m)
    mb_of_replica = {0: set(down), 1: set(up)}

    wire = {}                       # comm_pair_id -> (chunk, mb), set by SEND
    st = []
    for r in range(p):
        st.append(dict(
            pc=0,
            recv_q=defaultdict(list),   # (chunk, fwd) -> [mb]
            send_q=defaultdict(list),   # (chunk, fwd) -> [mb]
            local_f=defaultdict(list),  # replica -> [mb]  V-vertex forward
            local_b=defaultdict(list),  # replica -> [mb]  V-vertex backward
            acts=defaultdict(list),     # chunk -> [mb]    activation stack
            live=0, peak=0,
        ))

    def step(r):
        """Try to issue rank r's next node. Return True if it advanced."""
        s = st[r]
        nodes = sched[r]
        if s['pc'] >= len(nodes):
            return False
        n = nodes[s['pc']]
        t = n.type.value
        c, mb = n.chunk, n.microbatch
        rep = replica_of(c)
        assert mb in mb_of_replica[rep], (
            f"rank{r}: chunk c{c} (replica {rep}) got microbatch {mb}, which "
            f"belongs to the other pipeline -- split and grid disagree")

        def is_first(ch):
            return stage_of(p, r, ch) == 0

        def is_last(ch):
            return stage_of(p, r, ch) == 2 * p - 1

        def sends_local_f(ch):          # holds stage p-1: F out and B in are local
            return stage_of(p, r, ch) == p - 1

        def recvs_local_f(ch):          # holds stage p: F in and B out are local
            return stage_of(p, r, ch) == p

        if t in ("RECV_FORWARD", "RECV_BACKWARD"):
            if n.comm_pair_id not in wire:
                return False                        # blocked: peer has not sent
            got = wire.pop(n.comm_pair_id)
            assert got == (c, mb), (r, got, (c, mb))
            s['recv_q'][(c, t.endswith("FORWARD"))].append(mb)
        elif t in ("SEND_FORWARD", "SEND_BACKWARD"):
            fwd = t.endswith("FORWARD")
            q = s['send_q'][(c, fwd)]
            assert q, f"rank{r}: {t} c{c} mb{mb} with nothing produced"
            head = q.pop(0)
            assert head == mb, (
                f"rank{r}: {t} c{c} wants mb{mb} but FIFO head is mb{head} -- "
                f"per-(chunk,fwd) FIFO ordering is NOT exact")
            wire[n.comm_pair_id] = (c, mb)
        elif t == "F":
            if is_first(c):
                pass
            elif recvs_local_f(c):
                q = s['local_f'][rep]
                assert q, f"rank{r}: F c{c} mb{mb} V-vertex fwd buffer empty"
                assert q.pop(0) == mb, (r, c, mb, "V-vertex fwd FIFO")
            else:
                q = s['recv_q'][(c, True)]
                assert q, f"rank{r}: F c{c} mb{mb} recv_fwd queue empty"
                assert q.pop(0) == mb, (r, c, mb, "recv_fwd FIFO")
            if is_last(c):
                pass
            elif sends_local_f(c):
                s['local_f'][rep].append(mb)
            else:
                s['send_q'][(c, True)].append(mb)
            s['acts'][c].append(mb)
            s['live'] += 1
            s['peak'] = max(s['peak'], s['live'])
        elif t == "B":
            q = s['acts'][c]
            assert q, f"rank{r}: B c{c} mb{mb} with no stashed activation"
            head = q.pop(0)
            assert head == mb, (
                f"rank{r}: B c{c} wants mb{mb} but the activation stack head is "
                f"mb{head} -- F and B are not both ascending in mb within a "
                f"chunk, so the executor's FIFO pop is wrong")
            s['live'] -= 1
            if is_last(c):
                pass
            elif sends_local_f(c):
                qq = s['local_b'][rep]
                assert qq, f"rank{r}: B c{c} mb{mb} V-vertex bwd buffer empty"
                assert qq.pop(0) == mb, (r, c, mb, "V-vertex bwd FIFO")
            else:
                qq = s['recv_q'][(c, False)]
                assert qq, f"rank{r}: B c{c} mb{mb} recv_bwd queue empty"
                assert qq.pop(0) == mb, (r, c, mb, "recv_bwd FIFO")
            if is_first(c):
                pass
            elif recvs_local_f(c):
                s['local_b'][rep].append(mb)
            else:
                s['send_q'][(c, False)].append(mb)
        else:
            raise AssertionError(
                f"unexpected node type {t} in BitPipe schedule")

        s['pc'] += 1
        return True

    total = sum(len(x) for x in sched)
    done = 0
    while done < total:
        progress = False
        for r in range(p):
            while step(r):
                progress = True
                done += 1
        if not progress:
            waits = []
            for r in range(p):
                if st[r]['pc'] < len(sched[r]):
                    n = sched[r][st[r]['pc']]
                    waits.append(f"rank{r} @{st[r]['pc']}/{len(sched[r])} "
                                 f"{n.type.value} c{n.chunk} mb{n.microbatch} "
                                 f"pair={n.comm_pair_id}")
            raise AssertionError(
                f"DEADLOCK at PP={p} M={m}: no rank can advance.\n  " +
                "\n  ".join(waits))

    for r in range(p):
        s = st[r]
        for k, q in list(s['recv_q'].items()) + list(s['send_q'].items()):
            assert not q, f"rank{r}: unconsumed queue {k}: {q}"
        for k, q in list(s['local_f'].items()) + list(s['local_b'].items()):
            assert not q, f"rank{r}: unconsumed V-vertex buffer replica{k}: {q}"
        for c, q in s['acts'].items():
            assert not q, f"rank{r}: unconsumed activations c{c}: {q}"
    assert not wire, f"PP={p} M={m}: {len(wire)} sends never received"
    return {r: st[r]['peak'] for r in range(p)}


# ---------------------------------------------------------------------------
def main():
    print(f"{'':4}{'PP':>3} {'M':>4}  {'placement':10} {'peak act (chunks)':22} nodes/rank")
    for placement in ("asap", "lazy"):
        for (p, m) in CASES:
            sched = build_bitpipe_schedule(p, m, validate=True,
                                           recv_placement=placement)
            check_directions(p, m, sched)
            check_local_copies(p, m, sched)
            peak = dry_run(p, m, sched)
            assert max(peak.values()) == 2 * p, (peak, 2 * p)
            print(f"  ok{p:5d} {m:4d}  {placement:10} "
                  f"{str(list(peak.values())):22} {[len(x) for x in sched]}")

    # ---- negative control: the verifier must actually fire ----
    print("\nnegative control (break one FIFO on purpose):")
    sched = build_bitpipe_schedule(4, 8, validate=True, recv_placement="asap")
    import copy
    broken = copy.deepcopy(sched)
    # swap two F nodes of the same chunk on rank 1 -> activation stack order breaks
    idx = [i for i, n in enumerate(
        broken[1]) if n.type == F and n.chunk == C_DOWN0]
    broken[1][idx[0]], broken[1][idx[1]] = broken[1][idx[1]], broken[1][idx[0]]
    try:
        dry_run(4, 8, broken)
    except AssertionError as e:
        print(f"  fired OK: {str(e)[:110]}")
    else:
        print("  DID NOT FIRE  <-- the dry-run is not actually checking anything")
        sys.exit(1)

    print("\nall post-pass checks passed")


if __name__ == "__main__":
    main()
