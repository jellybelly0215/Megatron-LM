#!/usr/bin/env python3
"""Smoke-test build_tessel_order() without megatron.

Stubs only the four names tessel_schedule imports from megatron (F, B,
GraphConfig, ScheduledNode, run_schedule_passes, defer_recv_nodes,
chimera_microbatch_split) so the ORDER GENERATION can be exercised on a laptop.
run_schedule_passes itself is not stubbed meaningfully -- comm insertion has to
be checked on the real thing.
"""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))


def install_stubs():
    def mod(name):
        m = types.ModuleType(name)
        sys.modules[name] = m
        return m

    for n in ("megatron", "megatron.core", "megatron.core.pipeline_parallel"):
        mod(n)

    zbv = mod("megatron.core.pipeline_parallel.zbv_schedule")

    class _T(str):
        pass
    zbv.F, zbv.B = _T("F"), _T("B")

    class ScheduledNode:
        def __init__(self, type, stage, microbatch, chunk,
                     layer_group_idx, seq_split_idx=0):
            self.type = type
            self.stage = stage
            self.microbatch = microbatch
            self.chunk = chunk
            self.layer_group_idx = layer_group_idx
            self.seq_split_idx = seq_split_idx

        def __repr__(self):
            c = "d" if self.chunk == 0 else "u"
            return f"{self.type}{c}{self.layer_group_idx}m{self.microbatch}"
    zbv.ScheduledNode = ScheduledNode
    zbv.GraphConfig = lambda **kw: kw
    zbv.run_schedule_passes = lambda cfg, order, **kw: order

    cp = mod("megatron.core.pipeline_parallel.comm_placement")
    cp.defer_recv_nodes = lambda order, validate=True: order

    ch = mod("megatron.core.pipeline_parallel.chimera_schedule")

    def chimera_microbatch_split(p, m):
        n = p // 2
        down, up = [], []
        for k in range(m // p):
            down.extend(range(k * p, k * p + n))
            up.extend(range(k * p + n, (k + 1) * p))
        return down, up
    ch.chimera_microbatch_split = chimera_microbatch_split

    sys.path.insert(0, HERE)
    import tessel_plan
    sys.modules["megatron.core.pipeline_parallel.tessel_plan"] = tessel_plan


install_stubs()
os.environ.setdefault("TESSEL_MEM_BUDGET", "8")
os.environ.setdefault("TESSEL_BSPAN", "2")
sys.path.insert(0, HERE)
import tessel_schedule as ts  # noqa: E402

P = 4
print(f"plan: {ts._tp.plan_path(ts.PLACEMENT, P, ts._bspan(), ts._budget())}")

for M in (8, 16, 32, 64):
    order = ts.build_tessel_order(P, M)
    n = sum(len(x) for x in order)
    print(f"\n=== PP={P} M={M}: {n} compute nodes "
          f"({[len(x) for x in order]}) ===")
    if M == 8:
        for r, nodes in enumerate(order):
            print(f"  rank{r}: " + " ".join(map(repr, nodes)))

# guards
for M, why in ((4, "below the artifact size"), (6, "not divisible by PP"),
               (12, "not divisible by PP")):
    try:
        ts.build_tessel_order(P, M)
        print(f"\n!! M={M} should have been rejected ({why})")
    except AssertionError as e:
        print(f"\nM={M} rejected as expected: {str(e).splitlines()[0][:90]}")

# every megatron microbatch id used exactly twice? no -- exactly ONCE, and only
# in one replica. Check the partition.
order = ts.build_tessel_order(P, 16)
fwd = {}
for nodes in order:
    for nd in nodes:
        if nd.type == "F":
            fwd.setdefault(nd.microbatch, set()).add(nd.chunk)
assert set(fwd) == set(range(16)), "some microbatch id never runs"
assert all(len(v) == 1 for v in fwd.values()), \
    "a microbatch crossed replicas -- it must belong to exactly one"
print("\nmicrobatch partition OK: all 16 ids used, each in exactly one replica")
