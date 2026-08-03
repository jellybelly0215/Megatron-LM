#!/usr/bin/env python3
"""Milestone check: compare wgrads (main_grad) + peak memory between
PIPELINE_SCHEDULE=1f1b (full backward) and 1f1b_split (B then W).

The split-backward mechanism is proven equivalent to full backward iff:
  (1) every saved wgrad tensor is bit-identical across the two runs, AND
  (2) per-rank peak memory is identical.

wgrad files come from --save-wgrads-interval (train_step already calls
save_grads(args.save, state_dict, iter, "wgrads")). dgrad correctness is
implied: a wrong dgrad propagates to the next stage and corrupts that
stage's wgrad, so wgrad equality covers both B and W.

Usage:
  python compare_milestone.py --full ./ms_full --split ./ms_split
each dir = the --save tree plus the tee'd log.txt.
"""
import argparse
import glob
import os
import re
import sys

import torch

PEAK = re.compile(r"MILESTONE rank=(\d+)\s+iter=(\d+)\s+peak_bytes=(\d+)")


def find_wgrad_files(root):
    hits = set()
    for p in ["**/*wgrad*", "**/wgrads*", "**/*wgrads*/**"]:
        for f in glob.glob(os.path.join(root, p), recursive=True):
            if os.path.isfile(f):
                hits.add(f)
    return sorted(hits)


def load_flat(path):
    obj = torch.load(path, map_location="cpu")
    flat = {}

    def rec(prefix, o):
        if torch.is_tensor(o):
            flat[prefix] = o
        elif isinstance(o, dict):
            for k, v in o.items():
                rec(f"{prefix}/{k}" if prefix else str(k), v)
    rec("", obj)
    return flat


def compare_wgrads(full_dir, split_dir):
    ff = find_wgrad_files(full_dir)
    sf = find_wgrad_files(split_dir)
    print(f"full wgrad files : {len(ff)}")
    for f in ff:
        print("   ", f)
    print(f"split wgrad files: {len(sf)}")
    for f in sf:
        print("   ", f)
    if not ff or not sf:
        print("ERROR: no wgrad files found. Check --save and --save-wgrads-interval, "
              "and inspect save_grads() output path in checkpointing.py.")
        return False

    by_base_full = {os.path.basename(f): f for f in ff}
    by_base_split = {os.path.basename(f): f for f in sf}
    common = sorted(set(by_base_full) & set(by_base_split))
    if not common:
        print("ERROR: file basenames don't line up between runs:")
        print("  full :", sorted(by_base_full))
        print("  split:", sorted(by_base_split))
        return False

    all_ok = True
    for base in common:
        a = load_flat(by_base_full[base])
        b = load_flat(by_base_split[base])
        keys = sorted(set(a) & set(b))
        miss = sorted(set(a) ^ set(b))
        if miss:
            print(f"[{base}] WARNING: non-overlapping params: "
                  f"{miss[:5]}{'...' if len(miss) > 5 else ''}")
        file_ok = True
        max_abs = 0.0
        for k in keys:
            ta, tb = a[k], b[k]
            if ta.shape != tb.shape:
                print(f"[{base}] {k}: shape mismatch {ta.shape} vs {tb.shape}")
                file_ok = False
                continue
            if not torch.equal(ta, tb):
                d = (ta.float() - tb.float()).abs().max().item()
                max_abs = max(max_abs, d)
                file_ok = False
        status = "OK" if file_ok else f"DIFF (max|d|={max_abs:.3e})"
        print(f"[{base}] {len(keys)} tensors -> {status}")
        all_ok &= file_ok
    return all_ok


def parse_peak(log):
    out = {}
    if not os.path.isfile(log):
        return out
    with open(log) as f:
        for line in f:
            m = PEAK.search(line)
            if m:
                out[(int(m.group(1)), int(m.group(2)))] = int(m.group(3))
    return out


def compare_peak(full_dir, split_dir):
    pf = parse_peak(os.path.join(full_dir, "log.txt"))
    ps = parse_peak(os.path.join(split_dir, "log.txt"))
    if not pf or not ps:
        print("WARNING: no MILESTONE peak lines parsed; did you apply the peak patch?")
        return None
    keys = sorted(set(pf) & set(ps))
    ok = True
    print(f"{'rank,iter':>12} {'peak_full':>14} {'peak_split':>14} {'==':>4}")
    for k in keys:
        eq = pf[k] == ps[k]
        ok &= eq
        print(f"{str(k):>12} {pf[k]:>14} {ps[k]:>14} {str(eq):>4}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True)
    ap.add_argument("--split", required=True)
    args = ap.parse_args()

    print("=== wgrad (main_grad) comparison ===")
    wgrad_ok = compare_wgrads(args.full, args.split)
    print("\n=== peak memory comparison ===")
    peak_ok = compare_peak(args.full, args.split)

    print("\n=== MILESTONE RESULT ===")
    print(f"wgrad bit-identical : {'PASS' if wgrad_ok else 'FAIL'}")
    print(f"peak memory equal   : "
          f"{'PASS' if peak_ok else ('N/A' if peak_ok is None else 'FAIL')}")
    if wgrad_ok and peak_ok:
        print("\nSplit backward == full backward. Proceed to ZB-H1.")
        sys.exit(0)
    if not wgrad_ok:
        print("\n-> wgrad differs: check (B) grad_added_to_main_grad guard, "
              "or that gradient_accumulation_fusion is ON (W lost if off).")
    if peak_ok is False:
        print("\n-> peak differs: W closure holds activations too long; "
              "check what input/grad_output it captures.")
    sys.exit(1)


if __name__ == "__main__":
    main()