#!/usr/bin/env python3
"""Layer-wise wgrad comparison across schedules with different rank<->layer maps.

wgrad files are PER-RANK (mp_rank_00_00{r}.pth) and store param names with a
LOCAL layer index plus a chunk prefix (model_chunk0/ , model_chunk1/). The local
'decoder.layers.0' means different GLOBAL layers depending on (schedule, rank,
chunk). To compare ZB-V (V-shape build) against 1f1b (staircase build), we remap
(rank, chunk, local_layer) -> GLOBAL layer index using each run's schedule.

Global layer offset (PP=4, VP=2, num_layers=8, 1 layer per virtual chunk):
  staircase (1f1b/interleaved): offset(chunk, rank) = chunk*P + rank
  v-shape   (zb_v):             chunk0 -> rank ;  chunk1 -> P + (P-1-rank)
  bitpipe (4 chunks, L/(2P) each, every global layer covered TWICE):
      c0 -> rank ; c1 -> 2P-1-rank ; c2 -> P-1-rank ; c3 -> P+rank

Usage:
  layer_wgrad_compare.py --a DIR_A --map-a {staircase|vshape} \
                         --b DIR_B --map-b {staircase|vshape} \
                         --iter 1 [--pp 4] [--vp 2] [--nlayers 8] [--show 0]
"""
import argparse
import glob
import os
import re
import sys
import torch


def rank_of(path):
    m = re.search(r"mp_rank_\d+_0*(\d+)\.pth$", os.path.basename(path))
    return int(m.group(1)) if m else None


def global_layer(mapping, chunk, rank, local_layer, P, layers_per_chunk):
    if mapping == "staircase":
        base = (chunk * P + rank) * layers_per_chunk
    elif mapping in ("vshape", "dualpipev"):
        if chunk % 2 == 0:
            eff = rank
        else:
            eff = P - 1 - rank
        base = (chunk * P + eff) * layers_per_chunk
    elif mapping == "bitpipe":
        # 4 chunks = 2 REPLICAS x 2 V chunks. Each chunk is HALF a pipeline stage
        # (L/(2P) layers) because a replica is a 2P-stage V. Both replicas span
        # the SAME global layer range, so every global index appears TWICE --
        # same situation as chimera, but with 4 chunks and half-size chunks.
        # stage_of(): c0 = r, c1 = 2P-1-r, c2 = P-1-r, c3 = P+r.  See
        # bitpipe_schedule.stage_of -- keep these two in sync.
        stage = {0: rank,
                 1: 2 * P - 1 - rank,
                 2: P - 1 - rank,
                 3: P + rank}[chunk]
        base = stage * layers_per_chunk
    elif mapping == "chimera":
        # Two model REPLICAS, not two slices of one model:
        #   chunk0 = replica0 stage rank ; chunk1 = replica1 stage (P-1-rank)
        # Both replicas span the SAME global layer range, so every global index
        # appears TWICE. layers_per_chunk is L/P here (a full stage), not
        # L/(P*VP) -- see _lpc().
        stage = rank if chunk == 0 else (P - 1 - rank)
        base = stage * layers_per_chunk
    else:
        raise ValueError(mapping)
    return base + local_layer


def canon(name, mapping, rank, P, layers_per_chunk):
    """Return a schedule-independent key for a param.

    - decoder.layers.<L> params -> ('layer', global_L, suffix_after_layer)
    - embedding / output_layer / final_layernorm -> ('special', name_without_chunk)
    """
    m = re.match(r"model_chunk(\d+)/(.*)", name)
    if m:
        chunk = int(m.group(1))
        rest = m.group(2)
    else:
        chunk = 0
        rest = name
    lm = re.search(r"decoder\.layers\.(\d+)\.(.*)", rest)
    if lm:
        local_L = int(lm.group(1))
        suffix = lm.group(2)
        gL = global_layer(mapping, chunk, rank, local_L, P, layers_per_chunk)
        return ("layer", gL, suffix)
    # non-layer params: embedding (first chunk), output_layer/final_ln (last chunk)
    # these are schedule-independent by name (strip chunk prefix)
    return ("special", rest)


def load_run(d, it, mapping, P, layers_per_chunk):
    pat = os.path.join(d, "ckpt", "wgrads",
                       f"iter_{it:07d}", "mp_rank_00_*.pth")
    files = sorted(glob.glob(pat))
    if not files:
        print(f"  no wgrad files under {pat}", file=sys.stderr)
    out = {}     # canon_key -> tensor
    dups = []
    for f in files:
        r = rank_of(f)
        sd = torch.load(f, map_location="cpu", weights_only=False)
        flat = {}

        def _walk(prefix, obj):
            if isinstance(obj, torch.Tensor):
                flat[prefix] = obj
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    _walk(f"{prefix}/{k}" if prefix else str(k), v)
        _walk("", sd)
        for name, t in flat.items():
            if not hasattr(t, "shape"):
                continue
            key = canon(name, mapping, r, P, layers_per_chunk)
            if key in out:
                # Chimera: the SECOND copy is the other replica of the same stage.
                # After the stage-replica all-reduce the two must be bit-identical,
                # so do not silently overwrite -- compare. A mismatch here is
                # direct evidence that allreduce_stage_replica_grads() did not run
                # or reduced the wrong chunk pairing.
                prev = out[key]
                if prev.shape != t.shape:
                    dups.append((key, r, name, float('inf')))
                else:
                    d = (prev.float() - t.float()).abs().max().item()
                    dups.append((key, r, name, d))
                continue                       # keep the first copy
            out[key] = t
    return out, dups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--map-a", required=True,
                    choices=["staircase", "vshape", "chimera", "bitpipe", "dualpipev"])
    ap.add_argument("--b", required=True)
    ap.add_argument("--map-b", required=True,
                    choices=["staircase", "vshape", "chimera", "bitpipe", "dualpipev"])
    ap.add_argument("--iter", type=int, default=1)
    ap.add_argument("--pp", type=int, default=4)
    ap.add_argument("--vp", type=int, default=2)
    ap.add_argument("--vp-a", type=int, default=None,
                    help="VP for run A (defaults to --vp). Use 1 for plain 1f1b/gpipe.")
    ap.add_argument("--vp-b", type=int, default=None,
                    help="VP for run B (defaults to --vp).")
    ap.add_argument("--nlayers", type=int, default=8)
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--rtol", type=float, default=0.0,
                    help="max allowed relative diff. Default 0 = bit-identical, "
                         "which is the right bar for schedules that preserve the "
                         "gradient accumulation ORDER (zb_v / v_min / v_half: one "
                         "device accumulates all M microbatches ascending). "
                         "Chimera and BitPipe split a stage's gradient across two "
                         "replicas and re-sum it, so fp32 reassociation makes "
                         "bit-identity impossible; use 1e-5 there (~100x fp32 eps, "
                         "still ~4 orders below any structural error).")
    args = ap.parse_args()

    def _lpc(vp, mapping):
        # Chimera chunks are FULL pipeline stages (two replicas), so a chunk holds
        # L/P layers. Every other mapping slices one model into P*VP chunks.
        if mapping == "chimera":
            return max(args.nlayers // args.pp, 1)
        if mapping == "bitpipe":
            # A BitPipe chunk is HALF a stage: each replica is a 2P-stage V.
            # Using chimera's L/P here would double the layer span per chunk --
            # the shapes still match, so nothing crashes, and the comparison
            # silently pairs the WRONG global layers.
            return max(args.nlayers // (2 * args.pp), 1)
        lpc = args.nlayers // (args.pp * vp)
        return lpc if lpc >= 1 else 1

    vp_a = args.vp_a if args.vp_a is not None else args.vp
    vp_b = args.vp_b if args.vp_b is not None else args.vp
    lpc_a = _lpc(vp_a, args.map_a)
    lpc_b = _lpc(vp_b, args.map_b)

    A, dA = load_run(args.a, args.iter, args.map_a, args.pp, lpc_a)
    B, dB = load_run(args.b, args.iter, args.map_b, args.pp, lpc_b)

    for tag, dd, mp in (("A", dA, args.map_a), ("B", dB, args.map_b)):
        if not dd:
            continue
        bad = [x for x in dd if x[3] != 0.0]
        label = ("replica copies" if mp in ("chimera", "bitpipe")
                 else "duplicate keys")
        if bad:
            print(f"  [{tag}] {len(bad)}/{len(dd)} {label} DIFFER "
                  f"(max |d| = {max(x[3] for x in bad):.3e})")
            for k, r, n, d in bad[:5]:
                print(f"      {str(k):46s} rank{r} {n} |d|={d:.3e}")
            if mp in ("chimera", "bitpipe"):
                print("      -> stage-replica all-reduce did not equalise the two "
                      "replicas; check wrap_finalize_model_grads / chunk_order")
        else:
            print(f"  [{tag}] {len(dd)} {label}: all identical")

    if args.show:
        print(f"=== A keys (first {args.show}) ===")
        for k in sorted(map(str, A.keys()))[:args.show]:
            print("  ", k)
        print()

    common = sorted(set(A) & set(B), key=str)
    only_a = sorted(set(A) - set(B), key=str)
    only_b = sorted(set(B) - set(A), key=str)

    ok = diff = 0
    worst = []
    # canon_key -> (cos, norm_ratio) for relationship diagnosis
    rels = {}
    for k in common:
        ta, tb = A[k], B[k]
        if ta.shape != tb.shape:
            print(
                f"SHAPE MISMATCH {k}: {tuple(ta.shape)} vs {tuple(tb.shape)}")
            diff += 1
            continue
        a = ta.float().reshape(-1)
        b = tb.float().reshape(-1)
        # cos/norm in float64: a 38.6M-element fp32 dot product accumulates enough
        # error to report cos = +1.003, which is impossible and reads as a bug in
        # the schedule rather than in the metric. rel below stays fp32 -- that is
        # the quantity being judged and it must not change.
        a64 = a.double()
        b64 = b.double()
        na = a64.norm().item()
        nb = b64.norm().item()
        cos = (torch.dot(a64, b64).item() / (na * nb)
               ) if (na > 0 and nb > 0) else float('nan')
        nr = (nb / na) if na > 0 else float('inf')
        rels[k] = (cos, nr)
        d = (a - b).abs().max().item()
        rel = d / (a.abs().max().item() + 1e-12)
        if rel > args.rtol:
            diff += 1
            worst.append((rel, d, k))
        else:
            ok += 1
    print(f"\nlayer-wise compare (iter {args.iter}): OK={ok} DIFF={diff} "
          f"common={len(common)} onlyA={len(only_a)} onlyB={len(only_b)}")
    if only_a:
        print("  only in A:", [str(x) for x in only_a[:6]])
    if only_b:
        print("  only in B:", [str(x) for x in only_b[:6]])

    # ---- relationship diagnosis: cos and |b|/|a| reveal the bug class ----
    if rels:
        import statistics as _st
        coss = [c for c, _ in rels.values() if c == c]            # drop nan
        nrs = [n for _, n in rels.values() if n not in (float('inf'),)]

        def _q(xs):
            xs = sorted(xs)
            if not xs:
                return (float('nan'),) * 3
            return (xs[0], xs[len(xs)//2], xs[-1])
        c_lo, c_med, c_hi = _q(coss)
        n_lo, n_med, n_hi = _q(nrs)
        print(
            f"  cos(a,b):        min={c_lo:+.3f} median={c_med:+.3f} max={c_hi:+.3f}")
        print(
            f"  |b|/|a| ratio:   min={n_lo:.3f} median={n_med:.3f} max={n_hi:.3f}")
        print("  interpretation:  cos~+1,ratio~1=match | cos~+1,ratio=k=scale | "
              "cos~-1=SIGN FLIP | cos~0=uncorrelated")

    if worst:
        worst.sort(reverse=True)
        print("  worst diffs (with cos / ratio):")
        for rel, d, k in worst[:12]:
            c, nr = rels.get(k, (float('nan'), float('nan')))
            print(
                f"    {str(k):46s} max|d|={d:.3e} rel={rel:.3e} cos={c:+.3f} |b|/|a|={nr:.3f}")
    print("RESULT:", "PASS" if diff == 0 and len(common) > 0 else "FAIL")


if __name__ == "__main__":
    main()
