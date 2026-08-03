"""Max in-flight (issued isend, not yet matched by peer recv) per direction chain.
This is the ZB-H2 eager-threshold risk metric: each in-flight message holds one
activation-sized buffer that NCCL must either buffer or block on."""
import copy
from megatron.core.pipeline_parallel.zbv_schedule import build_vshape_schedule
from megatron.core.pipeline_parallel.chimera_schedule import build_chimera_schedule
from megatron.core.pipeline_parallel.comm_placement import defer_recv_nodes


def inflight(sched, cf=1.0, cb=2.0, cw=1.0):
    """Replay with the executor's semantics; track outstanding sends."""
    p = len(sched)
    idx = [0]*p
    t = [0.0]*p
    sent = {}
    live = set()
    peak_total = 0
    peak_chain = {}
    rem = sum(len(s) for s in sched)
    while rem:
        moved = False
        for r in range(p):
            while idx[r] < len(sched[r]):
                nd = sched[r][idx[r]]
                tv = nd.type.value
                if tv.startswith("SEND_"):
                    sent[nd.comm_pair_id] = t[r]
                    live.add((nd.comm_pair_id, nd.chunk,
                             tv.endswith("FORWARD")))
                    peak_total = max(peak_total, len(live))
                    for key in {(c, f) for _, c, f in live}:
                        n = sum(1 for _, c, f in live if (c, f) == key)
                        peak_chain[key] = max(peak_chain.get(key, 0), n)
                elif tv.startswith("RECV_"):
                    if nd.comm_pair_id not in sent:
                        break
                    t[r] = max(t[r], sent[nd.comm_pair_id])
                    live.discard(
                        (nd.comm_pair_id, nd.chunk, tv.endswith("FORWARD")))
                else:
                    t[r] += {"F": cf, "B": cb, "W": cw}[tv]
                idx[r] += 1
                rem -= 1
                moved = True
        if not moved:
            return None, None
    return peak_total, peak_chain


print(f"{'schedule':<20} {'placement':<10} {'peak in-flight':>14} {'worst chain':>12}")
cases = [("chimera M=8", lambda: build_chimera_schedule(4, 8, recv_placement="asap")),
         ("chimera M=32", lambda: build_chimera_schedule(
             4, 32, recv_placement="asap")),
         ("v_min M=8", lambda: build_vshape_schedule(4, 8, "v_min")),
         ("v_min M=32", lambda: build_vshape_schedule(4, 32, "v_min")),
         ("v_half M=32", lambda: build_vshape_schedule(4, 32, "v_half"))]
for name, fn in cases:
    base = fn()
    for mode, s in (("asap", base), ("lazy", defer_recv_nodes(copy.deepcopy(base)))):
        tot, chain = inflight(s)
        worst = max(chain.values()) if chain else 0
        print(f"{name:<20} {mode:<10} {tot:>14} {worst:>12}")
