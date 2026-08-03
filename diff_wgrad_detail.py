#!/usr/bin/env python3
"""Per-tensor wgrad diff to localize the split-backward error.

Tells you whether ALL params differ (systematic accumulation bug) or only
SOME (stale-input / specific-layer bug), and which ones.

Usage:
  python diff_wgrad_detail.py FULL.pth SPLIT.pth
e.g.
  python diff_wgrad_detail.py \
    ./ms_full/ckpt/wgrads/iter_0000001/mp_rank_00_000.pth \
    ./ms_split/ckpt/wgrads/iter_0000001/mp_rank_00_000.pth
"""
import sys
import torch


def flat(o, p=""):
    d = {}
    if torch.is_tensor(o):
        d[p] = o
    elif isinstance(o, dict):
        for k, v in o.items():
            d.update(flat(v, f"{p}/{k}" if p else str(k)))
    return d


def main():
    a = torch.load(sys.argv[1], map_location="cpu")
    b = torch.load(sys.argv[2], map_location="cpu")
    fa, fb = flat(a), flat(b)
    keys = sorted(set(fa) & set(fb))
    print(f"{'param':<58} {'shape':<16} {'max|d|':>11} {'rel':>9} {'st'}")
    n_ok = n_bad = 0
    for k in keys:
        ta, tb = fa[k], fb[k]
        if ta.shape != tb.shape:
            print(f"{k:<58} SHAPE {tuple(ta.shape)} vs {tuple(tb.shape)}")
            n_bad += 1
            continue
        if torch.equal(ta, tb):
            status, mx, rel = "OK", 0.0, 0.0
            n_ok += 1
        else:
            d = (ta.float() - tb.float()).abs()
            mx = d.max().item()
            denom = ta.float().abs().max().item() or 1.0
            rel = mx / denom
            status = "DIFF"
            n_bad += 1
        short = k if len(k) <= 56 else "..." + k[-53:]
        print(f"{short:<58} {str(tuple(ta.shape)):<16} {mx:>11.3e} {rel:>9.2e} {status}")
    print(f"\nOK={n_ok}  DIFF={n_bad}")
    print("\nInterpretation:")
    print("  ALL DIFF  -> systematic: W accumulation path (B-guard / DDP hook timing)")
    print("  SOME DIFF -> localized: stale capture in specific layers, or first/last only")


if __name__ == "__main__":
    main()