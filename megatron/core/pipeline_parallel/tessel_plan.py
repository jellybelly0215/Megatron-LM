# Copyright (c) 2025. Tessel plan loading / unrolling (dependency-free core).
#
# Tessel: Boosting Distributed Execution of Large DNN Models via Flexible
# Schedule Search (Lin, Miao, Xu, Li, Saarikivi, Maleki, Yang, HPCA'24).
# Reference implementation: https://github.com/zhiqi-0/Tessel (MIT).
#
# ============================================================================
# WHAT THIS FILE IS, AND WHAT IT DELIBERATELY IS NOT
# ============================================================================
# Tessel is not a schedule. It is a SEARCH SYSTEM: given an operator placement
# and a memory budget it runs a Z3 search for a repetend plus a warmup and a
# cooldown. The search takes 20 s to hours for PP=4 and it is NOT a property of
# the schedule -- putting it anywhere near the executor would bias median_ms
# along the swept axes, which is the exact defect already found and removed
# twice here (the O(M^2) python builders for zb_v / v_min / v_half / chimera,
# up to ~1224 ms at M=64). Tessel's search is three orders of magnitude worse.
#
# So the split is hard:
#   OFFLINE  tools/tessel_search/  vendored upstream + z3 -> a JSON artifact
#   COMMITTED  tessel_plans/xshape_p{P}_b{BSPAN}_mem{M}.json
#   RUNTIME  this file: load JSON -> unroll to M -> ordered blocks per device
#
# This file imports nothing: no megatron, no z3, no numpy. That is enforced by
# verify_tessel.py, which imports it in a bare interpreter.
#
# ============================================================================
# WHY THE PLACEMENT IS RE-DERIVED HERE INSTEAD OF READ FROM THE JSON
# ============================================================================
# THE BUG THIS AVOIDS. Upstream SchedPlan.load() rebuilds every Block with
# empty .before/.after sets -- the JSON has no dependency field. But
# SchedPlan.unroll() computes the steady-state period as
#
#       period = rspan + rofst
#
# and rofst is derived by walking exactly those .before/.after edges to find how
# far the next repetend can slide up. With the edges gone, rofst silently
# evaluates to 0 and the unrolled plan is packed as tightly as rspan allows.
# add_block() only asserts DEVICE SLOT conflicts, so a violated cross-repetend
# data dependency raises nothing at all: you get a plausible-looking schedule
# that deadlocks or computes on a tensor that has not arrived.
#
# For xshape/p4/bspan2/mem8 the true rofst happens to be 0, so loaded-unroll and
# in-memory-unroll agree (verified). That is luck, not a guarantee, and it will
# not hold across the memory-budget sweep.
#
# THE FIX. The dependency graph is a property of the PLACEMENT, not of the
# searched schedule, so it can be reconstructed exactly. block_roles() below
# re-derives the whole (gid -> role) table from the placement definition, and
# restore_dependencies() rebuilds the edges before any unroll happens.
#
# The re-derivation must reproduce upstream's gid numbering exactly or every
# block gets the wrong role -- and since all stages are uniform the shapes still
# match, so a wrong role is silent corruption, not a crash. verify_tessel.py
# therefore diffs this table against upstream Composer's own gid assignment.

from typing import Dict, List, Tuple
import json
import os

__all__ = [
    "FW",
    "BW",
    "C_DOWN",
    "C_UP",
    "BlockRole",
    "block_roles",
    "successors",
    "load_plan",
    "restore_dependencies",
    "unroll",
    "plan_path",
]

FW, BW = "forward", "backward"

# Local model-chunk indices. IDENTICAL to chimera_schedule's convention:
#   chunk 0 = "down" replica, stage r on worker r
#   chunk 1 = "up"   replica, stage p-1-r on worker r
# Reusing the numbering is what lets chimera_replica.py (chunk_order, the pair
# all-reduce, the batch router) be reused verbatim.
C_DOWN, C_UP = 0, 1


class BlockRole:
    """What a gid means: which replica, which stage, forward or backward."""

    __slots__ = ("gid", "chunk", "stage", "btype", "device", "span", "memory")

    def __init__(self, gid, chunk, stage, btype, device, span, memory):
        self.gid = gid
        self.chunk = chunk
        self.stage = stage          # stage WITHIN the replica, 0..p-1
        self.btype = btype
        self.device = device        # the worker that owns it
        self.span = span
        self.memory = memory

    def __repr__(self):
        c = "d" if self.chunk == C_DOWN else "u"
        t = "F" if self.btype == FW else "B"
        return f"g{self.gid}({c}{self.stage}{t}@dev{self.device})"


def _xshape_blocks(p: int, bspan: int):
    """The (step, device, btype, chunk, stage) tuples of ONE Tessel micro-batch
    under the X-Shape placement, in upstream's own construction order.

    Mirrors Placement.xshape in examples/simulator/cases_tessel.py, which calls
    add_block_seq TWICE on one SchedPlan:

        down :  F on devices 0..p-1        then  B on devices p-1..0
        up   :  F on devices p-1..0        then  B on devices 0..p-1

    add_block_seq lays a chain out at consecutive steps, advancing by each
    block's span, so with forward span 1:

        down F stage i   -> step i,                device i
        up   F stage i   -> step i,                device p-1-i
        down B stage p-1-j -> step p + j*bspan,    device p-1-j
        up   B stage p-1-j -> step p + j*bspan,    device j

    NOTE THE CONSEQUENCE. One Tessel micro-batch is a PAIR of real
    micro-batches -- one through each replica -- carrying 4p blocks. So a
    Tessel plan unrolled to K micro-batches feeds 2K megatron micro-batches.
    Every M below is a megatron M; the Tessel count is M // 2.
    """
    out = []
    for i in range(p):
        out.append((i, i, FW, C_DOWN, i, 1, 1))
        out.append((i, p - 1 - i, FW, C_UP, i, 1, 1))
    for j in range(p):
        stage = p - 1 - j
        step = p + j * bspan
        out.append((step, p - 1 - j, BW, C_DOWN, stage, bspan, -1))
        out.append((step, j, BW, C_UP, stage, bspan, -1))
    return out


_PLACEMENTS = {"xshape": _xshape_blocks}


def block_roles(placement: str, p: int, bspan: int) -> Dict[int, BlockRole]:
    """gid -> BlockRole, reproducing upstream's numbering exactly.

    Upstream assigns gids in Composer.compose_n via

        for gid, blk in enumerate(micro.chain_blocks())

    and chain_blocks() walks steps ascending, sorting the blocks that START at
    each step by device[0] ascending. Both are reproduced below. Any deviation
    renames every block; verify_tessel.py diffs this against upstream.
    """
    assert placement in _PLACEMENTS, (
        f"unknown placement {placement!r}; known: {sorted(_PLACEMENTS)}")
    blocks = _PLACEMENTS[placement](p, bspan)
    blocks.sort(key=lambda b: (b[0], b[1]))     # (step, device)
    roles = {}
    for gid, (_step, dev, btype, chunk, stage, span, mem) in enumerate(blocks):
        roles[gid] = BlockRole(gid, chunk, stage, btype, dev, span, mem)
    return roles


def successors(roles: Dict[int, BlockRole]) -> Dict[int, List[int]]:
    """gid -> [gid] along the intra-micro-batch dependency chain.

    The chain per replica is F(0) -> F(1) -> ... -> F(p-1) -> B(p-1) -> ... ->
    B(0), which is what add_block_seq wires. Chunks never touch: a micro-batch
    goes through exactly one replica.
    """
    order = {}
    for r in roles.values():
        # a single monotone key over the whole chain: forwards ascend by stage,
        # backwards continue descending from the turn
        pos = r.stage if r.btype == FW else (2 * _p(roles) - 1 - r.stage)
        order.setdefault(r.chunk, []).append((pos, r.gid))
    succ = {g: [] for g in roles}
    for chunk, items in order.items():
        items.sort()
        for (_pa, a), (_pb, b) in zip(items, items[1:]):
            succ[a].append(b)
    return succ


def _p(roles) -> int:
    return max(r.stage for r in roles.values()) + 1


# ---------------------------------------------------------------------------
# plan artifacts
# ---------------------------------------------------------------------------
_PLAN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "tessel_plans")


def plan_path(placement: str, p: int, bspan: int, budget: int) -> str:
    return os.path.join(
        _PLAN_DIR, f"{placement}_p{p}_b{bspan}_mem{budget}.json")


class PlanBlock:
    """One scheduled block instance: a gid at a micro-batch index and a step."""

    __slots__ = ("gid", "mid", "step", "device", "span", "before", "after")

    def __init__(self, gid, mid, step, device, span):
        self.gid = gid
        self.mid = mid
        self.step = step
        self.device = device
        self.span = span
        self.before: List["PlanBlock"] = []
        self.after: List["PlanBlock"] = []

    def key(self):
        return (self.gid, self.mid)

    def __repr__(self):
        return f"<g{self.gid} m{self.mid} @{self.step} dev{self.device}>"


class Plan:
    def __init__(self, ndevs, blocks, repetend):
        self.ndevs = ndevs
        self.blocks: List[PlanBlock] = blocks
        self.repetend: Tuple[int, int] = repetend

    @property
    def nmids(self) -> int:
        return max(b.mid for b in self.blocks) + 1

    @property
    def nsteps(self) -> int:
        return max(b.step + b.span for b in self.blocks)

    def by_device(self, dev: int) -> List[PlanBlock]:
        return sorted((b for b in self.blocks if b.device == dev),
                      key=lambda b: b.step)


def load_plan(path: str) -> Plan:
    """Read a SchedPlan.save() artifact. Dependencies are NOT in the file;
    call restore_dependencies() before unroll()."""
    with open(path) as f:
        raw = json.load(f)
    blocks = []
    for b in raw["blocks"]:
        dev = b["device"]
        assert len(dev) == 1, (
            f"multi-device block {b} -- X-Shape has none. A shared block (the "
            f"full-device embedding in M-Shape / NN-Shape) needs a real TP group "
            f"and is out of scope for this harness at TP=1.")
        blocks.append(PlanBlock(b["gid"], b["mid"],
                      b["step"], dev[0], b["span"]))
    return Plan(raw["ndevs"], blocks, tuple(raw["repetend"]))


def restore_dependencies(plan: Plan, succ: Dict[int, List[int]]) -> None:
    """Rebuild before/after from the placement. See the header for why."""
    index = {}
    for b in plan.blocks:
        assert b.key() not in index, f"duplicate block {b.key()} in plan"
        index[b.key()] = b
    for b in plan.blocks:
        for s in succ[b.gid]:
            nxt = index.get((s, b.mid))
            if nxt is not None:
                b.after.append(nxt)
                nxt.before.append(b)
    # A dependency that exists in the placement but is missing from the plan
    # means the artifact is truncated. Every mid present must carry the FULL
    # block set -- that is Tessel's own necessary condition for a repetend.
    ngids = len(succ)
    for mid in range(plan.nmids):
        have = {b.gid for b in plan.blocks if b.mid == mid}
        assert have == set(range(ngids)), (
            f"plan micro-batch {mid} is missing gids "
            f"{sorted(set(range(ngids)) - have)}; the artifact does not match "
            f"placement (p, bspan)")


def unroll(plan: Plan, nmicros: int) -> Plan:
    """Extend the repetend to `nmicros` TESSEL micro-batches.

    A transcription of upstream SchedPlan.unroll() with two differences, both
    of which exist to make failure loud:
      - dependencies are required (asserted), because rofst is meaningless
        without them; upstream silently accepts empty edge sets
      - the device-slot conflict check is kept and extended to a dependency
        check, so a too-tight period is caught here rather than as a hang
    """
    rstart, rend = plan.repetend
    nmids = plan.nmids
    assert nmicros >= nmids, (
        f"cannot unroll to {nmicros} tessel micro-batches: the artifact "
        f"already contains {nmids}. At PP={plan.ndevs} this means "
        f"M >= {2 * nmids} megatron micro-batches.")
    assert any(b.after or b.before for b in plan.blocks), (
        "unroll() called on a plan with no dependency edges. Call "
        "restore_dependencies() first -- otherwise rofst degenerates to 0 and "
        "the steady state is packed tighter than the data flow allows, with no "
        "error raised. See this file's header.")

    ref = {}
    for b in plan.blocks:
        ref.setdefault(b.gid, b)

    def in_rep(b):
        return b is not None and rstart <= b.step < rend

    # rspan: the widest per-device extent of the repetend window
    rspan = 0
    for dev in range(plan.ndevs):
        rb = [b for b in plan.by_device(dev) if in_rep(b)]
        assert rb, f"device {dev} has no block inside the repetend window"
        rspan = max(rspan, max(b.step + b.span for b in rb)
                    - min(b.step for b in rb))

    index = {b.key(): b for b in plan.blocks}

    # rofst: how much the next repetend must slide beyond rspan so that every
    # cross-repetend edge (same gid, mid+1) still lands after its producer.
    rofst = 0
    for b in plan.blocks:
        if not in_rep(b):
            continue
        for nxt in b.after:
            shifted = index.get((nxt.gid, nxt.mid + 1))
            if in_rep(shifted):
                rofst = max(rofst, shifted.step - b.step - rspan)
        for prv in b.before:
            shifted = index.get((prv.gid, prv.mid + 1))
            if in_rep(shifted):
                rofst = max(rofst,
                            shifted.step + shifted.span - b.step - rspan)
    period = rspan + rofst

    out: List[PlanBlock] = []

    def emit(gid, mid, step, dev):
        out.append(PlanBlock(gid, mid, step, dev, ref[gid].span))

    for b in plan.blocks:                      # warmup
        if b.step < rstart:
            emit(b.gid, b.mid, b.step, b.device)
    for k in range(nmicros - nmids + 1):       # steady state
        for b in plan.blocks:
            if in_rep(b):
                emit(b.gid, b.mid + k, b.step + period * k, b.device)
    tail = nmicros - nmids
    for b in plan.blocks:                      # cooldown
        if b.step >= rend:
            emit(b.gid, b.mid + tail, b.step + period * tail, b.device)

    new = Plan(plan.ndevs, out, (rstart, rend + period * tail))
    _assert_no_overlap(new)
    return new


def _assert_no_overlap(plan: Plan) -> None:
    """Exclusive execution: one block per device per step."""
    for dev in range(plan.ndevs):
        busy = {}
        for b in plan.by_device(dev):
            for t in range(b.step, b.step + b.span):
                clash = busy.get(t)
                assert clash is None, (
                    f"device {dev} slot {t} taken by both {clash} and {b}. "
                    f"The unrolled period is too tight -- this is what a lost "
                    f"dependency edge looks like when it happens to collide.")
                busy[t] = b
