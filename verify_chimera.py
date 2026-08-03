"""Standalone verification for chimera_schedule.py (no torch / no megatron runtime)."""
import sys
from collections import defaultdict

from megatron.core.pipeline_parallel.chimera_schedule import (
    build_chimera_order, build_chimera_schedule, chimera_microbatch_split,
    chimera_reference_times,
)
from megatron.core.pipeline_parallel.zbv_schedule import F, B, CommDirection

FAIL = []


def check(cond, msg):
    if not cond:
        FAIL.append(msg)
        print(f"    FAIL: {msg}")
    return cond


# ---------------------------------------------------------------- 1. grid
def t1_grid(p, m):
    cells = chimera_reference_times(p, m)
    n = p // 2
    K = m // p
    for r in range(p):
        ts = [c[0] for c in cells[r]]
        check(len(ts) == len(set(ts)), f"p{p} m{m} r{r}: slot conflict")
        check(len(ts) == 4 * n * K, f"p{p} m{m} r{r}: node count {len(ts)}")
    span = max(c[0] for cs in cells.values() for c in cs) + 1
    busy = 4 * n * K
    ideal = (p - 2) / (2 * m + p - 2)
    check(span - busy == p - 2, f"p{p} m{m}: bubbles {span-busy} != {p-2}")
    check(abs((span - busy) / span - ideal) < 1e-9,
          f"p{p} m{m}: ratio {(span-busy)/span:.4f} != paper {ideal:.4f}")
    return span, busy


# ------------------------------------------------- 2. dependency + coverage
def t2_deps(p, m):
    cells = chimera_reference_times(p, m)
    t = {}
    for r, cs in cells.items():
        for (tt, ty, ch, mb, s) in cs:
            key = (ty, ch, s, mb)
            check(key not in t, f"p{p} m{m}: duplicate node {key}")
            t[key] = tt
    down, up = chimera_microbatch_split(p, m)
    check(sorted(down + up) == list(range(m)),
          f"p{p} m{m}: mb split not a partition")
    check(not (set(down) & set(up)),
          f"p{p} m{m}: mb ids overlap between pipelines")
    for (ty, ch, s, mb), tt in t.items():
        check(mb in (down if ch == 0 else up),
              f"p{p} m{m}: mb{mb} on wrong chunk")
        if ty == F and s > 0:
            check(t[(F, ch, s - 1, mb)] < tt,
                  f"p{p} m{m}: F dep c{ch} s{s} mb{mb}")
        if ty == B:
            prev = t[(B, ch, s + 1, mb)] if s < p - 1 else t[(F, ch, s, mb)]
            check(prev < tt, f"p{p} m{m}: B dep c{ch} s{s} mb{mb}")
    # every (chunk, mb) does exactly p F and p B
    cnt = defaultdict(int)
    for (ty, ch, s, mb) in t:
        cnt[(ty, ch, mb)] += 1
    for k, v in cnt.items():
        check(v == p, f"p{p} m{m}: {k} count {v} != {p}")


# ---------------------------------------- 3. placement implied by the order
def t3_placement(p, m):
    order = build_chimera_order(p, m)
    for r in range(p):
        for nd in order[r]:
            check(nd.stage == r, f"p{p}: node.stage mismatch")
            expect_lgi = r if nd.chunk == 0 else p - 1 - r
            check(nd.layer_group_idx == expect_lgi,
                  f"p{p} r{r} c{nd.chunk}: lgi {nd.layer_group_idx} != {expect_lgi}")
    # pre/post table the model-placement patch must reproduce
    tbl = {}
    for r in range(p):
        tbl[(r, 0)] = (r == 0, r == p - 1)
        tbl[(r, 1)] = (r == p - 1, r == 0)
    return tbl


# ------------------------------------------- 4. passes + comm direction
def t4_passes(p, m):
    sched = build_chimera_schedule(p, m, validate=True)   # asserts internally
    dirs = defaultdict(set)
    counts = defaultdict(int)
    for r in range(p):
        for nd in sched[r]:
            tv = nd.type.value
            counts[tv] += 1
            if tv.startswith("SEND_") or tv.startswith("RECV_"):
                fwd = tv.endswith("FORWARD")
                is_send = tv.startswith("SEND_")
                to_next = nd.comm_direction == CommDirection.NEXT
                # normalise to "does this chain flow low->high rank"
                flow_up = to_next if is_send else (not to_next)
                dirs[(nd.chunk, fwd)].add(flow_up)
    check(counts["W"] == 0, "Chimera must emit no W nodes")
    check(counts["F"] == p * m and counts["B"] == p * m,
          f"p{p} m{m}: F/B counts {counts['F']}/{counts['B']} != {p*m}")
    # must match schedules._zbv_pred(chunk, fwd) == ((chunk == 0) == fwd)
    for (chunk, fwd), s in sorted(dirs.items()):
        check(len(s) == 1, f"p{p}: mixed direction for chunk{chunk} fwd={fwd}")
        expect = (chunk == 0) == fwd
        check(next(iter(s)) == expect,
              f"p{p}: chunk{chunk} fwd={fwd} flow_up={s} != _zbv_pred {expect}")
    # send/recv pairing
    check(counts["SEND_FORWARD"] == counts["RECV_FORWARD"], "SF/RF mismatch")
    check(counts["SEND_BACKWARD"] == counts["RECV_BACKWARD"], "SB/RB mismatch")
    # each replica crosses p-1 wires per mb, per direction
    check(counts["SEND_FORWARD"] == (p - 1) * m,
          f"p{p} m{m}: SEND_FORWARD {counts['SEND_FORWARD']} != {(p-1)*m}")
    return sched, counts


# ------------------------------------------------------ 5. peak activations
def t5_peak(p, m):
    cells = chimera_reference_times(p, m)
    peaks = []
    for r in range(p):
        ev = sorted((c[0], +1 if c[1] == F else -1) for c in cells[r])
        cur = mx = 0
        for _t, d in ev:
            cur += d
            mx = max(mx, cur)
        peaks.append(mx)
    return peaks


# ------------------------------------------------------------------ gantt
def gantt(p, m):
    cells = chimera_reference_times(p, m)
    span = max(c[0] for cs in cells.values() for c in cs) + 1
    print(f"    time  {''.join(str(t % 10) for t in range(span))}")
    for r in range(p):
        row = ["."] * span
        for (t, ty, ch, mb, s) in cells[r]:
            row[t] = ("f" if ch == 0 else "F") if ty == F else (
                "b" if ch == 0 else "B")
        print(f"    P{r}    {''.join(row)}")
    print("          lower=down replica(chunk0)  UPPER=up replica(chunk1)  .=bubble")


# -------------------------------------------------------------------- main
print("=" * 72)
print("1-3) grid / dependency / placement")
for p in (4, 6, 8, 10):
    for m in (p, 2 * p, 3 * p, 4 * p):
        t1_grid(p, m)
        t2_deps(p, m)
        t3_placement(p, m)
print("     ok: PP in {4,6,8,10} x K in {1,2,3,4}")

print("\n4) ZB passes + validate_communication + direction table")
for p in (4, 6, 8):
    for m in (p, 2 * p, 4 * p):
        t4_passes(p, m)
print("     ok: run_schedule_passes / validate_communication pass; "
      "directions match _zbv_pred")

print("\n5) PP=4 summary (our target box)")
print(f"     {'M':>4} {'span':>5} {'busy':>5} {'bub':>4} {'ratio':>7} {'paper':>7} {'peak(act)':>18}")
for m in (4, 8, 12, 16, 24, 32):
    span, busy = t1_grid(4, m)
    peaks = t5_peak(4, m)
    ideal = (4 - 2) / (2 * m + 4 - 2)
    print(f"     {m:>4} {span:>5} {busy:>5} {span-busy:>4} "
          f"{(span-busy)/span:>7.4f} {ideal:>7.4f}   {str(peaks):>16}")

print("\n6) PP=4, M=8 ideal grid")
gantt(4, 8)

print("\n7) rank order (PP=4, M=4) -- what the executor will walk")
sched = build_chimera_schedule(4, 4)
for r in range(4):
    seq = []
    for nd in sched[r]:
        tv = nd.type.value
        short = {"SEND_FORWARD": "sf", "RECV_FORWARD": "rf",
                 "SEND_BACKWARD": "sb", "RECV_BACKWARD": "rb"}.get(tv, tv)
        seq.append(f"{short}{nd.chunk}.{nd.microbatch}")
    print(f"     P{r}: " + " ".join(seq))

print("\n8) pre/post_process table the placement patch must reproduce (PP=4)")
tbl = t3_placement(4, 8)
print("     rank chunk  stage  pre    post")
for (r, c), (pre, post) in sorted(tbl.items()):
    st = r if c == 0 else 4 - 1 - r
    print(f"     {r:>4} {c:>5}  {st:>5}  {str(pre):<6} {post}")

print("\n" + "=" * 72)
print(f"{'ALL PASS' if not FAIL else f'{len(FAIL)} FAILURES'}")
sys.exit(1 if FAIL else 0)
