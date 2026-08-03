#!/usr/bin/env python3
"""Quantify how much the schedule lru_cache changes median_ms for v_min/v_half/zb_v.

WHY: forward_backward_vshape_pipelining rebuilt the schedule on EVERY iteration.
That is pure serial python before any GPU work is enqueued, so it adds directly
to wall-clock iteration time:

      M      v_min   v_half    zb_v    zb_h1
      8       25.4     24.3    26.8      0.3   ms / iteration
     16       85.5     82.7    92.7      0.6
     32      311.9    306.7   381.0      1.3
     64     1223.6   1262.6  1222.7      4.0

The bias is O(M^2) and M is a swept axis, so it can flip winner calls along M.
gpipe/1f1b/interleaved/looped_bfs never call these builders (bias = 0), and
zb_h1/zb_h2 top out at 4 ms which is below the observed run-to-run noise
(+-14 ms), so only v_min / v_half / zb_v are affected.

HOW: reuse sweep_pp.run_cell verbatim so warmup handling, median extraction and
worker cleanup are IDENTICAL to the sweep -- otherwise the delta is not
comparable with the existing CSV. PP_SCHED_CACHE=0 reproduces the pre-caching
behaviour (sweep_pp.build_cmd does env = dict(os.environ), so the variable
propagates to the torchrun child).

Usage (from the Megatron-LM root, same args as the sweep):
  python3 calib_cache.py \
      --data-path /autopp/data/common_pile/my-gpt3_00_text_document \
      --vocab-file /autopp/data/common_pile/bpe/vocab.json \
      --merge-file /autopp/data/common_pile/bpe/merges.txt
"""
import argparse
import os
import sys

import sweep_pp

# (model, seq, mbs, gbs, policy, vp) -- all present in sweep_pp.cells()
# medium = 24 layers / hidden 1024, satisfies layers % (PP*2) == 0.
CELLS = [
    ('medium', 1024, 1, 8, 'v_min', 2),    # M=8   expect ~25 ms
    ('medium', 1024, 1, 32, 'v_min', 2),   # M=32  expect ~312 ms
    ('medium', 1024, 1, 64, 'v_min', 2),   # M=64  expect ~1224 ms  <- max bias
]

# python-side generation cost measured offline, for the "does it match?" column
EXPECTED_MS = {8: 25.4, 16: 85.5, 32: 311.9, 64: 1223.6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-path', required=True)
    ap.add_argument('--vocab-file', required=True)
    ap.add_argument('--merge-file', required=True)
    ap.add_argument('--script', default='pretrain_gpt.py')
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--measure', type=int, default=80)
    ap.add_argument('--cell-timeout', type=int, default=1800)
    a = ap.parse_args()

    print(f"{'cell':<34} {'cache=0':>10} {'cache=1':>10} "
          f"{'delta':>10} {'expected':>10} {'match':>7}")
    print("-" * 86)

    rows = []
    for (model, seq, mbs, gbs, pol, vp) in CELLS:
        M = gbs // mbs
        res = {}
        for mode in ('0', '1'):
            os.environ['PP_SCHED_CACHE'] = mode
            os.environ.pop('PP_RECV_PLACEMENT', None)   # default 'asap'
            r = sweep_pp.run_cell(model, seq, mbs, gbs, pol, vp, a)
            res[mode] = r
            print(f"  [{pol} M={M} cache={mode}] {r['status']} "
                  f"median={r['median_ms']} peak={r['peak_MB']}", flush=True)

        tag = f"{model} seq{seq} mbs{mbs} gbs{gbs} M{M} {pol}"
        if res['0']['status'] == 'OK' and res['1']['status'] == 'OK':
            m0, m1 = float(res['0']['median_ms']), float(res['1']['median_ms'])
            delta = m0 - m1
            exp = EXPECTED_MS.get(M, float('nan'))
            # within 40% of the predicted python cost => mechanism confirmed
            match = 'yes' if abs(delta - exp) <= 0.4 * exp else 'NO'
            print(f"{tag:<34} {m0:>10.1f} {m1:>10.1f} "
                  f"{delta:>10.1f} {exp:>10.1f} {match:>7}")
            rows.append((tag, m0, m1, delta, exp, match))
        else:
            print(
                f"{tag:<34} {res['0']['status']:>10} {res['1']['status']:>10}")

    print("\nsummary")
    for tag, m0, m1, d, e, match in rows:
        pct = d / m0 * 100 if m0 else 0
        print(f"  {tag:<34} cached is {pct:5.1f}% faster  "
              f"({d:.0f} ms, predicted {e:.0f} ms, match={match})")
    print("\nCompare cache=0 against the corresponding row already in the CSV: "
          "they should agree, which is what proves the CSV is the 'before' state.")


if __name__ == '__main__':
    sys.exit(main())
