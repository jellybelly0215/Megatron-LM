#!/usr/bin/env python3
"""Cross-check tessel_plan.py against the upstream Tessel reference.

Run OFFLINE only (it imports the vendored upstream package and z3 through it).

  python3 verify_tessel.py --repo /path/to/Tessel --plan xshape_p4_b2_mem8.json

Checks, in order of how silently they fail if wrong:

  1. gid numbering        -- a mismatch renames every block. All stages are
                             uniform so the tensor shapes still line up: no
                             crash, just gradients accumulated into the wrong
                             stage. This is the single most dangerous check.
  2. dependency chain     -- our reconstruction vs upstream's add_block_seq edges
  3. unroll equivalence   -- our port vs upstream, block for block
  4. executor precondition-- per (device, chunk), F and B both in ascending
                             microbatch order. The chimera executor pops
                             input_tensors[chunk] and recv_fwd_q[chunk] FIFO;
                             if this ever fails it pairs the wrong activation
                             with the wrong gradient. Silent again.
  5. bubble / peak memory -- reported, not asserted: these are the numbers that
                             go in the writeup.
"""
import tessel_plan as tp
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def check_no_heavy_imports():
    """tessel_plan must not drag z3 / numpy / megatron into the runtime."""
    banned = {"z3", "numpy", "megatron", "torch", "more_itertools"}
    seen = banned & set(sys.modules)
    assert not seen, f"tessel_plan pulled in {sorted(seen)}"
    print("[1/6] runtime import surface clean (no z3/numpy/torch/megatron)")


def upstream_micro(mod, p, bspan):
    SchedPlan, Block = mod.SchedPlan, mod.Block
    FW, BW = "forward", "backward"
    s = SchedPlan(p)
    f = [Block(0, 1, 1, FW) for _ in range(p)]
    b = [Block(0, bspan, -1, BW) for _ in range(p)]
    s.add_block_seq(f + b,
                    [[d] for d in range(p)] + [[d] for d in range(p)][::-1])
    f2 = [Block(0, 1, 1, FW) for _ in range(p)]
    b2 = [Block(0, bspan, -1, BW) for _ in range(p)]
    s.add_block_seq(f2 + b2,
                    [[d] for d in range(p)][::-1] + [[d] for d in range(p)])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="clone of zhiqi-0/Tessel")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--p", type=int, default=4)
    ap.add_argument("--bspan", type=int, default=2)
    ap.add_argument("--placement", default="xshape")
    ap.add_argument("--nmicros", type=int, nargs="*",
                    default=[4, 6, 8, 16, 32])
    args = ap.parse_args()

    check_no_heavy_imports()
    sys.path.insert(0, args.repo)
    from tessel.schedule import schedplan as up

    roles = tp.block_roles(args.placement, args.p, args.bspan)
    succ = tp.successors(roles)

    # ---- 1. gid numbering -------------------------------------------------
    micro = upstream_micro(up, args.p, args.bspan)
    for gid, blk in enumerate(micro.chain_blocks()):
        blk.gid = gid
    for gid, blk in enumerate(micro.chain_blocks()):
        r = roles[gid]
        assert micro.device(blk) == (r.device,), (
            f"gid{gid}: upstream dev {micro.device(blk)} vs ours {r.device}")
        assert blk.btype == r.btype, f"gid{gid}: btype {blk.btype} vs {r.btype}"
        assert blk.span == r.span, f"gid{gid}: span {blk.span} vs {r.span}"
    assert len(roles) == len(micro.all_blocks()) == 4 * args.p
    print(f"[2/6] gid numbering matches upstream for all {len(roles)} blocks")

    # ---- 2. dependency chain ---------------------------------------------
    up_succ = {blk.gid: sorted(a.gid for a in blk.after)
               for blk in micro.all_blocks()}
    assert up_succ == {g: sorted(v) for g, v in succ.items()}, (
        f"dependency mismatch\nupstream: {up_succ}\nours:     {succ}")
    print("[3/6] dependency chain matches upstream")

    # ---- 3. unroll equivalence -------------------------------------------
    ours = tp.load_plan(args.plan)
    tp.restore_dependencies(ours, succ)

    theirs = up.SchedPlan.load(args.plan)
    idx = {(b.gid, b.mid): b for b in theirs.all_blocks()}
    for (gid, mid), blk in idx.items():
        for s in succ[gid]:
            nxt = idx.get((s, mid))
            if nxt is not None:
                up.Block.make_dependency(blk, nxt)
    assert theirs.validate(complete=False), "upstream rejects the loaded plan"

    for nm in args.nmicros:
        if nm < ours.nmids:
            continue
        a = tp.unroll(ours, nm)
        b = theirs.unroll(nm)
        mine = sorted((x.gid, x.mid, x.step, x.device) for x in a.blocks)
        yours = sorted((x.gid, x.mid, b.step(x), b.device(x)[0])
                       for x in b.all_blocks())
        assert mine == yours, (
            f"unroll({nm}) differs from upstream\n"
            f"  ours  nsteps={a.nsteps} nblocks={len(mine)}\n"
            f"  theirs nsteps={b.nsteps} nblocks={len(yours)}\n"
            f"  first divergence: "
            f"{next((m, y) for m, y in zip(mine, yours) if m != y)}")
    print(f"[4/6] unroll matches upstream for nmicros={args.nmicros}")

    # ---- 4. executor precondition ----------------------------------------
    for nm in args.nmicros:
        if nm < ours.nmids:
            continue
        u = tp.unroll(ours, nm)
        for dev in range(u.ndevs):
            seen = {}
            for blk in u.by_device(dev):
                r = roles[blk.gid]
                k = (r.chunk, r.btype)
                prev = seen.get(k)
                assert prev is None or blk.mid > prev, (
                    f"FIFO violated at nmicros={nm} dev{dev} chunk{r.chunk} "
                    f"{r.btype}: mid {blk.mid} after {prev}. The chimera "
                    f"executor pops input_tensors[chunk] / recv_*_q[chunk] in "
                    f"order and would pair the wrong activation with the wrong "
                    f"gradient -- no exception, wrong numbers.")
                seen[k] = blk.mid
    print("[5/6] per-(device, chunk) microbatch order is monotone: the chimera "
          "executor's FIFO assumption holds")

    # ---- 5. numbers for the writeup --------------------------------------
    print("[6/6] measurements")
    for nm in args.nmicros:
        if nm < ours.nmids:
            continue
        u = tp.unroll(ours, nm)
        peak, busy = [], []
        for dev in range(u.ndevs):
            cur = pk = 0
            occ = 0
            for blk in u.by_device(dev):
                cur += roles[blk.gid].memory
                pk = max(pk, cur)
                occ += blk.span
            peak.append(pk)
            busy.append(occ)
        bubble = 1 - min(busy) / u.nsteps
        print(f"      M={2*nm:3d} (tessel {nm:2d})  nsteps={u.nsteps:4d}  "
              f"peak={peak}  bubble={bubble:.3f}")
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
