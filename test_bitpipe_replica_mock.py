#!/usr/bin/env python3
# Copyright (c) 2025. bitpipe_replica.py -- single-process, no-torch simulation.
#
# WHY THIS EXISTS
#   NCCL requires collectives on a communicator to be issued in the SAME ORDER on
#   every member. bitpipe_replica issues, per iteration:
#       p//2 * broadcast   (initial weight sync, one per parameter)
#       1     all_reduce   (preflight order check)
#       up to 4 async all_reduce groups (eager, in schedule-completion order)
#       the remaining all_reduce groups (final, in ascending-stage order)
#   With chimera's 2 chunks the ordering could be argued by hand. With 4 chunks
#   the completion order is NOT the ascending-stage order, so it has to be
#   checked. A mismatch corrupts the reduction or hangs -- and a check performed
#   after a hang is worthless, so it has to be checked here, off the box.
#
#   This drives the REAL functions (not a reimplementation) by faking torch and
#   parallel_state, once per rank, and then compares each pair's recorded
#   collective sequence, keyed by GLOBAL STAGE rather than local chunk index.
#
# SELF-ISOLATING. Fakes torch AND stubs out megatron entirely, then loads the
# four real modules from your tree BY FILE PATH. So it never imports the real
# megatron (which would explode against the fake torch) and it does test YOUR
# files, catching a botched copy.
#
# Run:  python3 test_bitpipe_replica_mock.py [--tree /autopp/Megatron-LM]

import sys
import types

# ---------------------------------------------------------------------------
# fake torch
# ---------------------------------------------------------------------------
RECORD = []          # (op, detail...) for the rank currently being simulated
CUR_RANK = [0]
PP_SIZE = [4]


class FakeT:
    def __init__(self, data, tag=None):
        self.d = list(data) if isinstance(data, (list, tuple)) else [data]
        self.tag = tag

    def clone(self):
        return FakeT(self.d, self.tag)

    def detach(self):
        return self

    def float(self):
        return self

    def numel(self):
        return len(self.d)

    def tolist(self):
        return list(self.d)


class _Handle:
    def __init__(self, tag):
        self.tag = tag

    def wait(self):
        RECORD.append(('wait', self.tag))


class _Op:
    def __init__(self, n):
        self.n = n

    def __repr__(self):
        return self.n


class _ReduceOp:
    SUM, MIN, MAX = _Op('SUM'), _Op('MIN'), _Op('MAX')


def _new_group(ranks):
    return ('pg', tuple(sorted(ranks)))


def _get_process_group_ranks(pg):
    if pg == ('pp',):
        return list(range(PP_SIZE[0]))
    return list(pg[1])


def _broadcast(t, src, group):
    RECORD.append(('broadcast', t.tag, src))


def _all_reduce(t, op=None, group=None, async_op=False):
    RECORD.append(('allreduce', t.tag, str(op)))
    if async_op:
        return _Handle(t.tag)
    return None


def _equal(a, b):
    return a.d == b.d


def _make_torch():
    torch = types.ModuleType('torch')
    torch.Tensor = FakeT
    torch.long = 'long'
    # tag carries the VALUE: _assert_pair_consistent's signature is
    # [n_tensors, total_numel], and a chunk-vs-stage pairing bug shows up ONLY as
    # a differing numel. Tagging it 'sig' with no value made every shape check
    # look identical across the pair and hid exactly that bug.
    torch.tensor = lambda data, dtype=None, device=None: FakeT(
        data, tag=('sig', tuple(data)))
    torch.equal = _equal
    d = types.ModuleType('torch.distributed')
    d.ReduceOp = _ReduceOp
    d.new_group = _new_group
    d.get_process_group_ranks = _get_process_group_ranks
    d.broadcast = _broadcast
    d.all_reduce = _all_reduce
    d.get_rank = lambda: CUR_RANK[0]
    d.is_initialized = lambda: True
    torch.distributed = d
    cuda = types.ModuleType('torch.cuda')
    cuda.current_device = lambda: 0
    cuda.synchronize = lambda: None
    torch.cuda = cuda
    sys.modules['torch'] = torch
    sys.modules['torch.distributed'] = d
    sys.modules['torch.cuda'] = cuda
    return torch


# ---------------------------------------------------------------------------
# stub megatron + load the real modules by file path
# ---------------------------------------------------------------------------
PP_DIR = [None]


def _pkg(name):
    m = types.ModuleType(name)
    m.__path__ = []
    sys.modules[name] = m
    return m


def _load(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_megatron(tree):
    """Stub megatron/megatron.core, then exec the four real files by path."""
    import os
    pp = os.path.join(tree, 'megatron', 'core', 'pipeline_parallel')
    if not os.path.isdir(pp):
        pp = tree                      # allow pointing straight at the directory
    PP_DIR[0] = pp
    need = ['zbv_schedule.py', 'comm_placement.py',
            'bitpipe_schedule.py', 'bitpipe_replica.py']
    missing = [f for f in need if not os.path.isfile(os.path.join(pp, f))]
    assert not missing, (
        f"missing under {pp}: {missing}. Pass --tree /path/to/Megatron-LM")
    print(f"loading real modules from {pp}")

    _pkg('megatron')
    core = _pkg('megatron.core')
    _pkg('megatron.core.pipeline_parallel')

    ps = types.ModuleType('megatron.core.parallel_state')
    ps.get_pipeline_model_parallel_rank = lambda: CUR_RANK[0]
    ps.get_pipeline_model_parallel_world_size = lambda: PP_SIZE[0]
    ps.get_pipeline_model_parallel_group = lambda: ('pp',)
    ps.get_tensor_model_parallel_world_size = lambda: 1
    ps.get_context_parallel_world_size = lambda: 1
    ps.get_data_parallel_world_size = lambda: 1
    ps.get_virtual_pipeline_model_parallel_world_size = lambda: 4
    sys.modules['megatron.core.parallel_state'] = ps
    core.parallel_state = ps

    base = 'megatron.core.pipeline_parallel.'
    for f in need:
        _load(base + f[:-3], os.path.join(pp, f))
    return ps


def _reset(br):
    """Clear bitpipe_replica's per-run globals.

    hasattr() FIRST. setattr() on a module NEVER fails for an unknown name -- it
    just creates a new attribute -- so a reset list that has drifted from the
    module silently resets nothing and leaves the real global carrying the
    previous rank's value. That is exactly what happened when _PREFLIGHT_DONE
    became _PREFLIGHT_M: rank0 ran the preflight, ranks 1.. skipped it, and the
    failure surfaced as a bogus "18 MISMATCHES" in a module that was correct.
    """
    for name, val in (('_PAIR', None),
                      ('_SHAPE_CHECKED', set()),
                      ('_EAGER_HANDLES', []),
                      ('_EAGER_CHUNKS', set()),
                      ('_PREFLIGHT_M', None)):
        assert hasattr(br, name), (
            f"bitpipe_replica has no module global {name!r}: this test's reset "
            f"list has drifted from the module. Fix the list -- do not ignore "
            f"this, an un-reset global makes every later rank inherit the "
            f"previous rank's state and the pair comparison reports phantom "
            f"mismatches."
        )
        setattr(br, name, val)


# ---------------------------------------------------------------------------
# fake model: 4 chunks, N params each, tagged (chunk, index)
# ---------------------------------------------------------------------------
class FakeParam:
    def __init__(self, tag, numel):
        self.data = FakeT([0.0] * numel, tag=('p', tag))
        self.main_grad = FakeT([0.0] * numel, tag=('g', tag))


class FakeChunk:
    def __init__(self, c, nparam, numel):
        self._p = [FakeParam((c, i), numel) for i in range(nparam)]

    def parameters(self):
        return list(self._p)


def make_model(p, r, nparam=2):
    """Parameter numel is a function of the GLOBAL STAGE, not the chunk index.

    That is how the real model looks: stage 0 carries the word embedding and
    stage 2p-1 the output layer, so their tensors are much larger than a middle
    stage's. Any code that pairs the two replicas by LOCAL CHUNK INDEX instead of
    by global stage then produces a numel mismatch, which is what
    _assert_pair_consistent is for -- and what this test must be able to see.
    """
    from megatron.core.pipeline_parallel.bitpipe_schedule import stage_of
    return [FakeChunk(c, nparam, numel=3 + stage_of(p, r, c)) for c in range(4)]


# ---------------------------------------------------------------------------
def simulate(p, m, eager, nparam=2):
    """Run the real functions once per rank. Returns {rank: [event, ...]}."""
    PP_SIZE[0] = p
    import megatron.core.pipeline_parallel.bitpipe_replica as br
    from megatron.core.pipeline_parallel.bitpipe_schedule import (
        build_bitpipe_schedule, stage_of, N_CHUNKS)
    from megatron.core.pipeline_parallel.zbv_schedule import B

    import os
    os.environ['PIPELINE_SCHEDULE'] = 'bitpipe'
    os.environ['BITPIPE_EAGER_SYNC'] = '1' if eager else '0'

    out = {}
    for r in range(p):
        CUR_RANK[0] = r
        _reset(br)
        RECORD.clear()
        model = make_model(p, r, nparam)

        br.sync_replica_weights(model)
        RECORD.append(('---', 'preflight'))
        br.preflight_check(m)
        RECORD.append(('---', 'backward'))

        # replay the executor: fire a chunk's reduction at its last backward
        nodes = build_bitpipe_schedule(p, m)[r]
        seen = {c: 0 for c in range(N_CHUNKS)}
        nb = {c: sum(1 for n in nodes if n.type is B and n.chunk == c)
              for c in range(N_CHUNKS)}
        for n in nodes:
            if n.type is B:
                seen[n.chunk] += 1
                if seen[n.chunk] == nb[n.chunk]:
                    br.start_eager_sync_chunk(model, n.chunk)
        RECORD.append(('---', 'finalize'))
        br.allreduce_stage_replica_grads(model)
        out[r] = list(RECORD)
    return out


def to_stage_view(p, r, events):
    """Rewrite chunk-local tags into GLOBAL STAGE, which is what must match."""
    from megatron.core.pipeline_parallel.bitpipe_schedule import stage_of
    view = []
    for e in events:
        if e[0] == 'broadcast':
            kind, (c, i) = e[1]
            view.append(('broadcast', stage_of(p, r, c), i, e[2]))
        elif e[0] == 'allreduce':
            if isinstance(e[1], tuple) and e[1][0] == 'sig':
                view.append(('allreduce', 'sig', e[1][1], e[2]))
            else:
                kind, (c, i) = e[1]
                view.append(('allreduce', stage_of(p, r, c), i, e[2]))
        elif e[0] == 'wait':
            kind, (c, i) = e[1]
            view.append(('wait', stage_of(p, r, c), i))
        else:
            view.append(e)
    return view


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--tree', default='.',
                    help='Megatron-LM root, or the pipeline_parallel dir itself')
    args = ap.parse_args()

    _make_torch()                    # must precede any megatron import
    _make_megatron(args.tree)

    bad = 0
    for p in (4, 6, 8):
        for m in (p, 2 * p, 4 * p):
            for eager in (True, False):
                ev = simulate(p, m, eager)
                for r in range(p):
                    a = to_stage_view(p, r, ev[r])
                    b = to_stage_view(p, p - 1 - r, ev[p - 1 - r])
                    if a != b:
                        bad += 1
                        print(f"MISMATCH PP={p} M={m} eager={eager} "
                              f"pair ({r},{p-1-r})")
                        for i, (x, y) in enumerate(zip(a, b)):
                            if x != y:
                                print(f"   first diff at {i}: {x}  vs  {y}")
                                break
                if p == 4 and m == 8:
                    print(f"\n--- PP=4 M=8 eager={eager}: rank0 collective "
                          f"sequence by STAGE ---")
                    for e in to_stage_view(4, 0, ev[0]):
                        print("   ", e)
    print()
    print("pairwise collective-order agreement:",
          "OK" if bad == 0 else f"{bad} MISMATCHES")

    # ---- negative control: break the authority rule ----
    print("\nnegative control: force src=me for every chunk (authority rule off)")
    import megatron.core.pipeline_parallel.bitpipe_replica as br
    import megatron.core.pipeline_parallel.bitpipe_schedule as bsch
    orig = bsch.replica_of
    bsch.replica_of = lambda c: 0            # every chunk looks like a down chunk
    br.replica_of = lambda c: 0
    PP_SIZE[0] = 4
    recs = {}
    for r in range(4):
        CUR_RANK[0] = r
        RECORD.clear()
        _reset(br)
        br.sync_replica_weights(make_model(4, r, 1))
        recs[r] = to_stage_view(4, r, list(RECORD))
    bsch.replica_of = orig
    if recs[0] == recs[3]:
        print("  DID NOT FIRE  <-- the pair comparison is not sensitive to src")
        sys.exit(1)
    print(f"  fired OK: rank0 {recs[0][0]}  vs  rank3 {recs[3][0]}")
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
