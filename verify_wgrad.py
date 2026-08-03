#!/usr/bin/env python3
# wgrad bit-identity 검증 — Megatron의 --save-wgrads-interval 저장 파일을 직접 비교.
#
# dump_wgrads 삽입 불필요. training.py의 save_grads가 이미 저장한 것을 읽는다.
#
# 저장 구조 (checkpointing.save_grads):
#   {save_dir}/wgrads/iter_{iter:07d}/mp_rank_{tp:02d}_{pp:03d}.pth
#   내용: torch.save({"model_chunk0": {param_name: main_grad_cpu, ...}, ...})
#
# 사용법:
#   python verify_wgrad.py ./zb_verify/1f1b ./zb_verify/zb_h1
#   python verify_wgrad.py ./zb_verify/1f1b ./zb_verify/zb_h1 --iter 1
#   python verify_wgrad.py ./zb_verify/1f1b ./zb_verify/zb_h1 --rtol 1e-6 --atol 1e-6
#
# 기본은 bit-identity(rtol=atol=0). FIFO 누적 순서 동일이라 BIT-IDENTICAL 기대.
# bf16 학습이면 미세 오차 가능 → 그때만 tol 완화.

import os
import sys
import glob
import argparse

import torch


def find_iter_dir(save_dir, iteration=None):
    base = os.path.join(save_dir, "wgrads")
    if not os.path.isdir(base):
        raise FileNotFoundError(f"no wgrads dir under {save_dir} (expected {base})")
    if iteration is not None:
        d = os.path.join(base, f"iter_{iteration:07d}")
        if not os.path.isdir(d):
            raise FileNotFoundError(f"missing {d}")
        return d
    iters = sorted(glob.glob(os.path.join(base, "iter_*")))
    if not iters:
        raise FileNotFoundError(f"no iter_* under {base}")
    return iters[-1]


def load_rank_files(iter_dir):
    out = {}
    for path in sorted(glob.glob(os.path.join(iter_dir, "mp_rank_*.pth"))):
        fname = os.path.basename(path)
        parts = fname.replace(".pth", "").split("_")
        pp = int(parts[3]) if len(parts) >= 4 else 0
        sd = torch.load(path, map_location="cpu")
        flat = {}
        for chunk_name, params in sd.items():
            for pname, t in params.items():
                flat[f"{chunk_name}.{pname}"] = t
        out[pp] = flat
    return out


def compare(dir_a, dir_b, iteration=None, rtol=0.0, atol=0.0):
    ia = find_iter_dir(dir_a, iteration)
    ib = find_iter_dir(dir_b, iteration)
    print(f"A: {ia}")
    print(f"B: {ib}")
    ga = load_rank_files(ia)
    gb = load_rank_files(ib)

    ranks = sorted(set(ga) | set(gb))
    all_ok = True
    total = 0
    max_abs_all = 0.0
    max_rel_all = 0.0
    worst = None

    for r in ranks:
        if r not in ga or r not in gb:
            print(f"rank{r}: missing in {'A' if r not in ga else 'B'}")
            all_ok = False
            continue
        fa, fb = ga[r], gb[r]
        ka, kb = set(fa), set(fb)
        if ka != kb:
            only_a, only_b = ka - kb, kb - ka
            if only_a:
                print(f"rank{r}: only in A: {sorted(only_a)}")
            if only_b:
                print(f"rank{r}: only in B: {sorted(only_b)}")
            all_ok = False

        print(f"\n== pp_rank{r}: {len(ka & kb)} params ==")
        for name in sorted(ka & kb):
            a, b = fa[name], fb[name]
            total += 1
            if a.shape != b.shape:
                print(f"  [SHAPE] {name}: {tuple(a.shape)} vs {tuple(b.shape)}")
                all_ok = False
                continue
            a32 = a.float()
            b32 = b.float()
            diff = (a32 - b32).abs()
            max_abs = diff.max().item()
            denom = a32.abs().max().item()
            rel = max_abs / denom if denom > 0 else 0.0
            max_abs_all = max(max_abs_all, max_abs)
            if rel > max_rel_all:
                max_rel_all = rel
                worst = (rel, name, r)
            if torch.equal(a, b):
                flag = "BIT-IDENTICAL"
            elif max_abs <= atol + rtol * denom:
                flag = f"close       (abs={max_abs:.2e} rel={rel:.2e})"
            else:
                flag = f"MISMATCH    (abs={max_abs:.2e} rel={rel:.2e})"
                all_ok = False
            print(f"  {flag:42s} {name}")

    print(f"\n{'='*64}")
    print(f"params compared : {total}")
    print(f"max abs diff    : {max_abs_all:.3e}")
    print(f"max rel diff    : {max_rel_all:.3e}")
    if worst:
        print(f"worst rel layer : {worst[1]} (pp_rank{worst[2]}, rel={worst[0]:.2e})")
    print(f"RESULT          : {'PASS' if all_ok else 'FAIL'}")
    print(f"{'='*64}")
    return all_ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument("dir_a", help="reference save dir (e.g. ./zb_verify/1f1b)")
    ap.add_argument("dir_b", help="test save dir (e.g. ./zb_verify/zb_h1)")
    ap.add_argument("--iter", type=int, default=None, help="iteration (default: latest)")
    ap.add_argument("--rtol", type=float, default=0.0)
    ap.add_argument("--atol", type=float, default=0.0)
    args = ap.parse_args()
    ok = compare(args.dir_a, args.dir_b, iteration=args.iter, rtol=args.rtol, atol=args.atol)
    sys.exit(0 if ok else 1)