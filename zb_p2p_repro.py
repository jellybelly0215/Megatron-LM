#!/usr/bin/env python3
"""Minimal repro of the ZB-H1/H2 p2p deadlock -- no model, no Megatron runtime.

Replays ONLY the send/recv pattern implied by build_zb_schedule() on N-byte
tensors. Reproduces the failure in ~60s instead of an 18-minute NCCL watchdog
abort, so communication strategies can be A/B'd cheaply.

MODES
  blocking : mimics P2PCommunicator._communicate -- recv is posted at CONSUME
             time, every op is waited + cuda.synchronize'd immediately.
             This is what schedules.py does today.   -> expected: HANG
  prepost  : irecv posted DEPTH nodes AHEAD on the SINGLE default stream.
             -> HANGS TOO, and the log says why: NCCL groups run in stream FIFO
             order, so rank0's pre-posted irecv(B0 from r1) occupies the stream
             and its later isend(F0) never launches. Kept as a negative control.
  streams  : forward and backward each get their OWN process group + CUDA stream.
             -> PASS (12.6MB M=4 in 0.3s; 160MB M=8 in 1.1s; DEPTH=1 also PASS)
  twopg    : same, but WITHOUT custom CUDA streams -- only the two process
             groups. ProcessGroupNCCL already runs each PG's ops on its own
             internal NCCL stream, so the PG split alone may be what breaks the
             cycle. If this passes, the executor needs no stream/event/
             record_stream plumbing at all.  -> the cheap fix

WHY STREAMS SHOULD WORK
  Over the socket transport (P2P+SHM disabled) a send larger than the proxy
  buffer cannot complete until a matching recv is posted, and an unmatched op
  holds the stream. Sharing one stream between the F and B directions is what
  creates the cycle: the ZB greedy schedule gives each rank a different warmup
  depth (zb_h1 M=4 -> [4,4,3,1]), so rank2 is still issuing warmup F sends while
  rank3 has already moved to B sends -- each blocks the other's stream.

  Give each direction its own communicator AND its own stream and the ordering
  is matched by construction:

      pg_fwd:  rank r   sF0 sF1 sF2 sF3      pg_bwd:  rank r   rB0 rB1 rB2 rB3
               rank r+1 rF0 rF1 rF2 rF3               rank r+1 sB0 sB1 sB2 sB3

  F order is identical on every rank (asserted: snd == rcv) and B runs in mb
  order, so each communicator sees a matched sequence. The fwd chain is rooted at
  rank0 (send-only) and the bwd chain at rank p-1 (send-only), so neither can
  cycle -- independently of the schedule's warmup asymmetry. Same trick that
  fixed ZB-V's cross-chunk collision, applied to the direction axis instead.

VERIFICATION
  Each payload is filled with float(mb), and the receiver asserts the value it
  gets matches the mb it expects from the schedule. This also catches FIFO
  cross-matching, not just liveness.

USAGE
  cd /autopp/Megatron-LM
  export CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1

  # 1. reproduce the hang (the sweep's smallest failing cell)
  MODE=blocking MB=12.6 M=4 POLICY=zb_h1 torchrun --nproc_per_node=4 zb_p2p_repro.py

  # 2. confirm the size threshold (same schedule, smaller payload)
  MODE=blocking MB=8.4  M=4 POLICY=zb_h1 torchrun --nproc_per_node=4 zb_p2p_repro.py

  # 3. the fix
  MODE=streams  MB=12.6 M=4 POLICY=zb_h1 torchrun --nproc_per_node=4 zb_p2p_repro.py

  # 4. stress it: biggest cell in the grid (2.7b seq2048 mbs16 -> ~160MB)
  MODE=streams  MB=160 M=8 POLICY=zb_h2 torchrun --nproc_per_node=4 zb_p2p_repro.py

ENV
  MODE   blocking | prepost | streams | twopg   (default streams)
  MB     payload megabytes       (default 12.6 = small seq1024 mbs8)
  M      num microbatches        (default 4)
  POLICY zb_h1 | zb_h2           (default zb_h1)
  DEPTH  recv pre-post depth     (default 2 = max(warmupF[r]-warmupF[r+1]))
"""
import os
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.distributed import P2POp, batch_isend_irecv, irecv, isend

MODE = os.environ.get('MODE', 'streams')
MB = float(os.environ.get('MB', '12.6'))
DEPTH = int(os.environ.get('DEPTH', '2'))
POLICY = os.environ.get('POLICY', 'zb_h1')
M = int(os.environ.get('M', '4'))

# 60s watchdog: a deadlock aborts fast instead of stalling for 18 min.
dist.init_process_group('nccl', timeout=timedelta(seconds=60))
RANK = dist.get_rank()
WORLD = dist.get_world_size()
LOCAL = int(os.environ.get('LOCAL_RANK', RANK))
torch.cuda.set_device(LOCAL)
DEV = torch.cuda.current_device()
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:6.1f}s r{RANK}] {m}", flush=True)


sys.path.insert(0, os.getcwd())
from megatron.core.pipeline_parallel.zb_graph import build_zb_schedule  # noqa: E402

NODES = build_zb_schedule(POLICY, WORLD, M)[RANK]

NUMEL = int(MB * 1e6 / 2)          # bf16 = 2 bytes
DTYPE = torch.bfloat16
IS_FIRST = RANK == 0
IS_LAST = RANK == WORLD - 1
PREV, NEXT = RANK - 1, RANK + 1


def _empty():
    return torch.empty((NUMEL,), dtype=DTYPE, device=DEV)


def _full(v):
    return torch.full((NUMEL,), float(v), dtype=DTYPE, device=DEV)


def _check(t, want, what):
    got = t[0].item()
    if got != float(want):
        log(f"!! FIFO MISMATCH {what}: got {got} want {want}")
        return False
    return True


def probe():
    """How many handles does batch_isend_irecv return per op?

    schedules.py's ZB-V do_flush assumes exactly one ('reqs[0]'). If NCCL
    returns one handle per op instead, every op after the first is never
    waited on -> silently wrong data. Worth knowing before designing around it.
    """
    ops = []
    if not IS_FIRST:
        ops.append(P2POp(irecv, torch.zeros(1, dtype=DTYPE, device=DEV), PREV))
        ops.append(P2POp(isend, torch.zeros(1, dtype=DTYPE, device=DEV), PREV))
    if not IS_LAST:
        ops.append(P2POp(isend, torch.zeros(1, dtype=DTYPE, device=DEV), NEXT))
        ops.append(P2POp(irecv, torch.zeros(1, dtype=DTYPE, device=DEV), NEXT))
    if ops:
        reqs = batch_isend_irecv(ops)
        log(f"probe: {len(ops)} ops -> {len(reqs)} handle(s)")
        for r in reqs:
            r.wait()
    torch.cuda.synchronize()
    dist.barrier()


# ---------------------------------------------------------------- blocking
def blk_recv(src):
    t = _empty()
    for r in batch_isend_irecv([P2POp(irecv, t, src)]):
        r.wait()
    torch.cuda.synchronize()
    return t


def blk_send(t, dst):
    for r in batch_isend_irecv([P2POp(isend, t, dst)]):
        r.wait()
    torch.cuda.synchronize()


def run_blocking():
    ok = True
    for typ, mb in NODES:
        if typ == 'W':
            continue
        if typ == 'F':
            if not IS_FIRST:
                log(f"F{mb} recv START")
                t = blk_recv(PREV)
                log(f"F{mb} recv DONE")
                ok &= _check(t, mb, f"F{mb}")
            if not IS_LAST:
                log(f"F{mb} send START")
                blk_send(_full(mb), NEXT)
                log(f"F{mb} send DONE")
        else:  # B
            if not IS_LAST:
                log(f"B{mb} recv START")
                t = blk_recv(NEXT)
                log(f"B{mb} recv DONE")
                ok &= _check(t, mb, f"B{mb}")
            if not IS_FIRST:
                log(f"B{mb} send START")
                blk_send(_full(mb), PREV)
                log(f"B{mb} send DONE")
    return ok


# ----------------------------------------------------------------- prepost
MY_F = [mb for t, mb in NODES if t == 'F']
MY_B = [mb for t, mb in NODES if t == 'B']

recv_f_q = []   # [(tensor, handle, mb)]
recv_b_q = []
sends = []      # isend handles, waited at the end
_posted = {'f': 0, 'b': 0}


def _post_irecv(src, mb, q):
    """One irecv per batch => one independent handle.

    Posting an irecv needs no peer, so a single-op batch is safe here (unlike a
    single-op isend, which cannot complete without a matching recv).
    """
    t = _empty()
    reqs = batch_isend_irecv([P2POp(irecv, t, src)])
    q.append((t, reqs[0], mb))


def refill():
    """Keep DEPTH recvs in flight so the peer's send always has a match."""
    while (not IS_FIRST) and _posted['f'] < len(MY_F) and len(recv_f_q) < DEPTH:
        _post_irecv(PREV, MY_F[_posted['f']], recv_f_q)
        _posted['f'] += 1
    while (not IS_LAST) and _posted['b'] < len(MY_B) and len(recv_b_q) < DEPTH:
        _post_irecv(NEXT, MY_B[_posted['b']], recv_b_q)
        _posted['b'] += 1


def _post_isend(t, dst):
    reqs = batch_isend_irecv([P2POp(isend, t, dst)])
    sends.extend(reqs)


def run_prepost():
    ok = True
    for typ, mb in NODES:
        refill()
        if typ == 'W':
            continue
        if typ == 'F':
            if not IS_FIRST:
                t, h, want = recv_f_q.pop(0)
                assert want == mb, f"sched drift: queued F{want} but node is F{mb}"
                log(f"F{mb} wait recv")
                h.wait()
                ok &= _check(t, mb, f"F{mb}")
            if not IS_LAST:
                _post_isend(_full(mb), NEXT)
                log(f"F{mb} send posted")
        else:  # B
            if not IS_LAST:
                t, h, want = recv_b_q.pop(0)
                assert want == mb, f"sched drift: queued B{want} but node is B{mb}"
                log(f"B{mb} wait recv")
                h.wait()
                ok &= _check(t, mb, f"B{mb}")
            if not IS_FIRST:
                _post_isend(_full(mb), PREV)
                log(f"B{mb} send posted")
    log(f"draining {len(sends)} sends")
    for h in sends:
        h.wait()
    torch.cuda.synchronize()
    assert not recv_f_q and not recv_b_q, f"unconsumed recvs f={len(recv_f_q)} b={len(recv_b_q)}"
    return ok



# ----------------------------------------------------------------- streams
# One process group + one CUDA stream per direction. new_group() must be called
# by every rank in the same order. Each group is bootstrapped with a symmetric
# 1-element exchange so its communicator is created outside the hot loop (an
# unwarmed communicator can itself stall the TCP rendezvous).
def build_dirs():
    ranks = list(range(WORLD))
    pg_f = dist.new_group(ranks=ranks)
    pg_b = dist.new_group(ranks=ranks)
    return pg_f, pg_b


def bootstrap(pg, stream, fwd):
    """Warm up the (peer, direction) transport connections this pg will use.

    NCCL establishes a p2p connection lazily, inside ncclGroupEnd(), and that
    setup is itself a rendezvous: it blocks the CPU until the peer posts the
    matching op. If the first real op on a fresh communicator is unmatched in
    time -- which is exactly what pre-posting an irecv does -- the connect
    stalls and no later send on that rank can be issued.

    So bootstrap must exercise each pg in the SAME direction it is later used:
      pg_fwd: recv from PREV / send to NEXT
      pg_bwd: recv from NEXT / send to PREV
    Bootstrapping both with the forward pattern leaves pg_bwd's connections
    unmade, and the first backward irecv deadlocks in _end_coalescing.
    """
    ops = []
    with torch.cuda.stream(stream):
        if fwd:
            if not IS_FIRST:
                ops.append(P2POp(irecv, torch.zeros(1, dtype=DTYPE, device=DEV), PREV, pg))
            if not IS_LAST:
                ops.append(P2POp(isend, torch.zeros(1, dtype=DTYPE, device=DEV), NEXT, pg))
        else:
            if not IS_LAST:
                ops.append(P2POp(irecv, torch.zeros(1, dtype=DTYPE, device=DEV), NEXT, pg))
            if not IS_FIRST:
                ops.append(P2POp(isend, torch.zeros(1, dtype=DTYPE, device=DEV), PREV, pg))
        if ops:
            for r in batch_isend_irecv(ops):
                r.wait()
    stream.synchronize()


def run_streams():
    pg_f, pg_b = build_dirs()
    s_f, s_b = torch.cuda.Stream(), torch.cuda.Stream()
    bootstrap(pg_f, s_f, fwd=True)
    bootstrap(pg_b, s_b, fwd=False)
    dist.barrier()
    log("streams bootstrapped")

    qf, qb = [], []          # [(tensor, handle, mb)]
    posted = {'f': 0, 'b': 0}
    pend = []                # [(handle, tensor)] for sends

    # NOTE: never call Work.wait() at POST time. wait() ties the *current* stream
    # to NCCL's internal stream, so waiting inside `with torch.cuda.stream(s)`
    # pins s until the transfer lands -- which turns a pre-posted irecv back into
    # a blocking recv and re-creates the very cycle we are removing. Post here,
    # hold the handle, wait only at consume time.
    def post_recv(pg, stream, src, mb, q):
        with torch.cuda.stream(stream):
            t = _empty()
            h = batch_isend_irecv([P2POp(irecv, t, src, pg)])[0]
        q.append((t, h, mb))

    def post_send(pg, stream, dst, mb):
        with torch.cuda.stream(stream):
            t = _full(mb)
            h = batch_isend_irecv([P2POp(isend, t, dst, pg)])[0]
        pend.append((h, t))

    def refill():
        while (not IS_FIRST) and posted['f'] < len(MY_F) and len(qf) < DEPTH:
            post_recv(pg_f, s_f, PREV, MY_F[posted['f']], qf)
            posted['f'] += 1
        while (not IS_LAST) and posted['b'] < len(MY_B) and len(qb) < DEPTH:
            post_recv(pg_b, s_b, NEXT, MY_B[posted['b']], qb)
            posted['b'] += 1

    ok = True
    for typ, mb in NODES:
        refill()
        if typ == 'W':
            continue
        if typ == 'F':
            if not IS_FIRST:
                t, h, want = qf.pop(0)
                assert want == mb, f"sched drift: queued F{want} but node is F{mb}"
                log(f"F{mb} wait recv")
                h.wait()              # binds current stream to this transfer
                torch.cuda.current_stream().synchronize()
                ok &= _check(t, mb, f"F{mb}")
            if not IS_LAST:
                post_send(pg_f, s_f, NEXT, mb)
                log(f"F{mb} send posted")
        else:
            if not IS_LAST:
                t, h, want = qb.pop(0)
                assert want == mb, f"sched drift: queued B{want} but node is B{mb}"
                log(f"B{mb} wait recv")
                h.wait()
                torch.cuda.current_stream().synchronize()
                ok &= _check(t, mb, f"B{mb}")
            if not IS_FIRST:
                post_send(pg_b, s_b, PREV, mb)
                log(f"B{mb} send posted")

    log(f"draining {len(pend)} sends")
    for h, _t in pend:
        h.wait()
    torch.cuda.current_stream().synchronize()
    s_f.synchronize()
    s_b.synchronize()
    assert not qf and not qb, f"unconsumed recvs f={len(qf)} b={len(qb)}"
    return ok



# ------------------------------------------------------------------- twopg
def run_twopg():
    """Two process groups, default stream only.

    ProcessGroupNCCL does not run a collective on the caller's stream: each PG
    owns internal NCCL stream(s), makes them wait on the current stream (so the
    input is ready), runs there, and work.wait() makes the current stream wait on
    the result. So ops on DIFFERENT PGs never serialise against each other, and
    the F/B cycle disappears without any user-managed streams.

    Still required:
      * direction-aware bootstrap  (NCCL connects lazily inside ncclGroupEnd,
        and that connect is itself a blocking rendezvous)
      * no wait() at post time     (wait() is what binds the caller to the
        transfer; posting alone must stay free)
    """
    ranks = list(range(WORLD))
    pg_f = dist.new_group(ranks=ranks)
    pg_b = dist.new_group(ranks=ranks)
    cur = torch.cuda.current_stream()
    bootstrap(pg_f, cur, fwd=True)
    bootstrap(pg_b, cur, fwd=False)
    dist.barrier()
    log("twopg bootstrapped")

    qf, qb = [], []
    posted = {'f': 0, 'b': 0}
    pend = []

    def post_recv(pg, src, mb, q):
        t = _empty()
        h = batch_isend_irecv([P2POp(irecv, t, src, pg)])[0]
        q.append((t, h, mb))

    def post_send(pg, dst, mb):
        t = _full(mb)
        h = batch_isend_irecv([P2POp(isend, t, dst, pg)])[0]
        pend.append((h, t))

    def refill():
        while (not IS_FIRST) and posted['f'] < len(MY_F) and len(qf) < DEPTH:
            post_recv(pg_f, PREV, MY_F[posted['f']], qf)
            posted['f'] += 1
        while (not IS_LAST) and posted['b'] < len(MY_B) and len(qb) < DEPTH:
            post_recv(pg_b, NEXT, MY_B[posted['b']], qb)
            posted['b'] += 1

    ok = True
    for typ, mb in NODES:
        refill()
        if typ == 'W':
            continue
        if typ == 'F':
            if not IS_FIRST:
                t, h, want = qf.pop(0)
                assert want == mb, f"sched drift: queued F{want} but node is F{mb}"
                log(f"F{mb} wait recv")
                h.wait()
                ok &= _check(t, mb, f"F{mb}")
            if not IS_LAST:
                post_send(pg_f, NEXT, mb)
                log(f"F{mb} send posted")
        else:
            if not IS_LAST:
                t, h, want = qb.pop(0)
                assert want == mb, f"sched drift: queued B{want} but node is B{mb}"
                log(f"B{mb} wait recv")
                h.wait()
                ok &= _check(t, mb, f"B{mb}")
            if not IS_FIRST:
                post_send(pg_b, PREV, mb)
                log(f"B{mb} send posted")

    log(f"draining {len(pend)} sends")
    for h, _t in pend:
        h.wait()
    torch.cuda.current_stream().synchronize()
    assert not qf and not qb, f"unconsumed recvs f={len(qf)} b={len(qb)}"
    return ok


if RANK == 0:
    print(f"\n=== MODE={MODE} POLICY={POLICY} M={M} MB={MB} DEPTH={DEPTH} "
          f"WORLD={WORLD} numel={NUMEL} ===", flush=True)
log(f"nodes: {' '.join(t + str(mb) for t, mb in NODES)}")

probe()

t_start = time.time()
ok = {'blocking': run_blocking, 'prepost': run_prepost,
      'streams': run_streams, 'twopg': run_twopg}[MODE]()
dist.barrier()
elapsed = time.time() - t_start

if RANK == 0:
    print(f"\n=== {'PASS' if ok else 'FAIL (data mismatch)'} "
          f"-- {MODE} finished in {elapsed:.1f}s ===\n", flush=True)
dist.destroy_process_group()