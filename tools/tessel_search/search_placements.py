#!/usr/bin/env python3
# Copyright (c) 2025. OFFLINE Tessel search driver.
#
# NEVER import this from the runtime. It pulls in z3 and runs a search that
# takes 20 s to hours; anywhere near the executor it would land in median_ms.
#
#   python3 search_placements.py --repo ~/Tessel --p 4 --bspan 2 \
#           --budgets 4 5 6 8 --nr 4 --out ../tessel_plans
#
# Produces  {placement}_p{P}_b{BSPAN}_mem{BUDGET}.json  next to a .prov.json
# recording exactly how it was made. The artifact is committed; the provenance
# is what lets someone else regenerate it byte for byte in a year.
#
# WHY bspan IS A FIRST-CLASS PARAMETER AND PART OF THE FILENAME
# Upstream's cases_tessel.py hardcodes backward span 3, the recompute figure.
# This harness does not enable recompute, so backward is dgrad + wgrad, about
# 2x forward. The searched schedule is a FUNCTION of that ratio -- it is the
# weakest provenance point of the whole policy, so it is encoded in the name
# rather than left implicit. Measure the real ratio on the box and re-search if
# it is not close to 2.

import argparse
import json
import os
import subprocess
import sys
import time

FW, BW = "forward", "backward"


def build_placement(mod, name, p, bspan):
    SchedPlan, Block = mod.SchedPlan, mod.Block
    s = SchedPlan(p)
    if name == "vshape":
        f = [Block(0, 1, 1, FW) for _ in range(p)]
        b = [Block(0, bspan, -1, BW) for _ in range(p)]
        s.add_block_seq(f + b,
                        [[d] for d in range(p)] + [[d] for d in range(p)][::-1])
        return s
    if name == "xshape":
        # Placement.xshape from examples/simulator/cases_tessel.py, with bspan
        # parameterised. Two chains on ONE plan: down then up.
        f = [Block(0, 1, 1, FW) for _ in range(p)]
        b = [Block(0, bspan, -1, BW) for _ in range(p)]
        s.add_block_seq(f + b,
                        [[d] for d in range(p)] + [[d] for d in range(p)][::-1])
        f2 = [Block(0, 1, 1, FW) for _ in range(p)]
        b2 = [Block(0, bspan, -1, BW) for _ in range(p)]
        s.add_block_seq(f2 + b2,
                        [[d] for d in range(p)][::-1] + [[d] for d in range(p)])
        return s
    raise ValueError(
        f"unknown placement {name!r}. M-Shape / NN-Shape / K-Shape need a "
        f"full-device block (an embedding sharded over every rank), which "
        f"means a real TP group -- out of scope at TP=1.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="clone of zhiqi-0/Tessel")
    ap.add_argument("--placement", default="xshape")
    ap.add_argument("--p", type=int, default=4)
    ap.add_argument("--bspan", type=int, default=2)
    ap.add_argument("--budgets", type=int, nargs="+", required=True)
    ap.add_argument("--nr", type=int, default=None,
                    help="fixed NR (compose_n). Default: let Composer.compose "
                         "raise NR until the memory budget is hit.")
    ap.add_argument("--out", default="tessel_plans")
    ap.add_argument("--timeout", type=int, default=7200)
    args = ap.parse_args()

    sys.path.insert(0, args.repo)
    from tessel.schedule import schedplan as sp
    from tessel.schedule.composer import Composer

    try:
        sha = subprocess.check_output(
            ["git", "-C", args.repo, "rev-parse", "HEAD"],
            text=True).strip()
    except Exception:
        sha = "unknown"

    os.makedirs(args.out, exist_ok=True)
    for budget in args.budgets:
        micro = build_placement(sp, args.placement, args.p, args.bspan)
        tag = f"{args.placement}_p{args.p}_b{args.bspan}_mem{budget}"
        print(f"\n===== {tag} =====", flush=True)
        print(micro)
        t0 = time.time()
        if args.nr is None:
            sched = Composer.compose(micro, budget)
        else:
            sched = Composer.compose_n(micro, budget, args.nr)
        if isinstance(sched, tuple):
            sched = sched[0]
        dt = time.time() - t0
        if sched is None:
            print(f"NO SOLUTION for budget={budget} after {dt:.0f}s")
            continue

        peaks = [sched.peak_memory(d) for d in range(args.p)]
        assert max(peaks) <= budget, (
            f"searched plan exceeds its own budget: peak {peaks} > {budget}")
        nmids = max(b.mid for b in sched.all_blocks()) + 1

        # bubble at a few sizes, from the UNROLLED plan -- the as-searched
        # warmup/cooldown are amortised away and quoting them is misleading
        bubbles = {}
        for k in (nmids, 8, 16, 32):
            if k < nmids:
                continue
            u = sched.unroll(k)
            busy = min(sum(1 for x in u.plans[d] if x is not None)
                       for d in range(args.p))
            bubbles[2 * k] = round(1 - busy / u.nsteps, 4)

        path = os.path.join(args.out, tag + ".json")
        sched.save(path)
        # Z3 IS NOT BIT-REPRODUCIBLE. Two runs of the same command can return
        # different models -- observed: peak [4,5,5,4] and [4,6,5,4] for
        # xshape/p4/b2/mem8, both zero-bubble, both within budget. So the
        # ARTIFACT is the record, not the command. Hash it and never regenerate
        # a plan that already has measurements attached to it.
        import hashlib
        with open(path, "rb") as f:
            sha256 = hashlib.sha256(f.read()).hexdigest()
        with open(os.path.join(args.out, tag + ".prov.json"), "w") as f:
            json.dump({
                "upstream": "https://github.com/zhiqi-0/Tessel",
                "upstream_sha": sha,
                "artifact_sha256": sha256,
                "placement": args.placement,
                "pp": args.p,
                "forward_span": 1,
                "backward_span": args.bspan,
                "backward_span_note":
                    "no activation recomputation in this harness: backward is "
                    "dgrad + wgrad ~= 2x forward. Upstream cases_tessel.py uses "
                    "3, which assumes per-layer recompute.",
                "memory_budget": budget,
                "memory_unit": "one chunk-activation (+1 per F, -1 per B)",
                "NR": nmids,
                "min_megatron_M": 2 * nmids,
                "search_seconds": round(dt, 1),
                "search_fn": "compose" if args.nr is None else f"compose_n(nr={args.nr})",
                "peak_memory_per_device": peaks,
                "bubble_by_megatron_M": bubbles,
            }, f, indent=2)
        print(f"saved {path}")
        print(f"  NR={nmids}  min M={2*nmids}  peak={peaks}  "
              f"bubble={bubbles}  search={dt:.0f}s")


if __name__ == "__main__":
    main()
