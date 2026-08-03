#!/usr/bin/env python3
"""STAGE A gate: native + gradient-accumulation-fusion ON, loss regression.

Validates that every PP policy produces the SAME per-iter loss as a 1f1b anchor
on the native (--transformer-impl local) backend with grad-accum-fusion ON.
ZB schedules (H1/H2) have bit-to-bit identical loss vs 1f1b under synchronous
semantics, so this is a cheap strong correctness check for them too.

Method (self-calibrating, no hardcoded tolerance):
  1. run anchor (1f1b)            -> loss_ref
  2. run anchor again (same seed) -> loss_ref2  => noise_floor = max|ref - ref2|
  3. each policy: max|loss - ref| must be <= factor * noise_floor
Captures peak mem + OOM too (H1 peak ~ 1f1b pMB; H2 larger ~ (2p-1)MB).

Run in the container (mirrors measure_pp.py ON build_cmd; flag ABSENT = fusion ON):
  python3 gate_native_fusion_on.py \
      --data-path /autopp/data/common_pile/my-gpt3_00_text_document \
      --vocab-file /autopp/data/common_pile/bpe/vocab.json \
      --merge-file /autopp/data/common_pile/bpe/merges.txt
"""
import argparse, json, os, re, statistics, subprocess

CONFIGS = {
    'small':  dict(layers=12, hidden=768,  heads=12),
    'medium': dict(layers=24, hidden=1024, heads=16),
    'large':  dict(layers=24, hidden=1536, heads=16),
    'xl':     dict(layers=24, hidden=2048, heads=16),
    '2.7b':   dict(layers=32, hidden=2560, heads=32),
}
# PIPELINE_SCHEDULE string -> needs VP? (edit strings to match your engine)
VP_POLICIES = {'interleaved_1f1b', 'looped_bfs'}
DEFAULT_POLICIES = ['gpipe', 'interleaved_1f1b', 'looped_bfs', 'zb_h1', 'zb_h2']

LOSS_RE = re.compile(r'lm loss:\s*([-\d.]+[Ee][+-][\d]+)')
ITER_RE = re.compile(r'elapsed time per iteration \(ms\):\s*([\d.]+)')
MEM_RE  = re.compile(r'max allocated:\s*([\d.]+)')
OOM_RE  = re.compile(r'out of memory|CUDA out of memory|OutOfMemoryError', re.I)


def pick_vp(layers, pp):
    """smallest vp>=2 with layers % (pp*vp) == 0 (VP=1 is degenerate, excluded)."""
    for vp in range(2, layers // pp + 1):
        if layers % (pp * vp) == 0:
            return vp
    return None


def vp_for(policy, a):
    """VP for this policy: 1 for non-VP; explicit --vp (validated) or auto-pick for VP."""
    c = CONFIGS[a.config]
    if policy not in VP_POLICIES:
        return 1
    if a.vp is not None:
        ok = a.vp >= 2 and c['layers'] % (a.pp * a.vp) == 0
        return a.vp if ok else None
    return pick_vp(c['layers'], a.pp)


def build_cmd(policy, a):
    c = CONFIGS[a.config]
    env = dict(os.environ)
    env.update(NCCL_P2P_DISABLE='1', NCCL_SHM_DISABLE='1', PIPELINE_SCHEDULE=policy)
    cmd = [
        'torchrun', f'--nproc_per_node={a.gpus}', a.script,
        '--num-layers', str(c['layers']), '--hidden-size', str(c['hidden']),
        '--num-attention-heads', str(c['heads']),
        '--seq-length', str(a.seq), '--max-position-embeddings', str(a.seq),
        '--pipeline-model-parallel-size', str(a.pp), '--tensor-model-parallel-size', '1',
        '--micro-batch-size', str(a.mbs), '--global-batch-size', str(a.gbs),
        '--train-iters', str(a.iters), '--log-interval', '1',
        '--eval-interval', '1000000', '--eval-iters', '0', '--split', '100,0,0',
        '--lr', '1e-4', '--seed', str(a.seed),
        '--data-path', a.data_path, '--vocab-file', a.vocab_file,
        '--merge-file', a.merge_file, '--tokenizer-type', 'GPT2BPETokenizer',
        '--no-masked-softmax-fusion', '--bf16',
    ]
    vp = vp_for(policy, a)
    if policy in VP_POLICIES:
        if vp is None:
            return None, None, None  # signal: no valid VP for this config/--vp
        cmd += ['--num-layers-per-virtual-pipeline-stage', str(c['layers'] // (a.pp * vp))]
    if a.no_fusion:
        cmd.append('--no-gradient-accumulation-fusion')
    # the chosen fusion state must actually land in cmd (no silent flip)
    present = '--no-gradient-accumulation-fusion' in cmd
    assert present == a.no_fusion, \
        f"fusion flag state mismatch: present={present} but --no-fusion={a.no_fusion}"
    return cmd, env, vp


def run(policy, a):
    cmd, env, vp = build_cmd(policy, a)
    if cmd is None:
        print(f"[SKIP {policy}] no valid VP for config={a.config} (pp={a.pp})", flush=True)
        return dict(losses=[], iters=[], peak=0.0, oom=False, crashed=False,
                    skipped=True, vp=None)
    print(f"\n[RUN {policy}] vp={vp}", flush=True)
    losses, iters, peak, oom, crashed, tail = [], [], 0.0, False, False, []
    try:
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            tail.append(line); tail = tail[-40:]
            if OOM_RE.search(line):
                oom = True
            m = LOSS_RE.search(line)
            if m:
                losses.append(float(m.group(1)))
            m = ITER_RE.search(line)
            if m:
                iters.append(float(m.group(1)))
            m = MEM_RE.search(line)
            if m:
                peak = max(peak, float(m.group(1)))
        if p.wait() != 0 and not iters and not oom:
            crashed = True
    except Exception:
        crashed = True
    if crashed or (oom and not losses):
        print("  !! run failed. tail:"); print(''.join(tail[-15:]), flush=True)
    print(f"  {len(losses)} loss lines, peak={peak:.0f}MB, oom={oom}, crashed={crashed}",
          flush=True)
    return dict(losses=losses, iters=iters, peak=peak, oom=oom, crashed=crashed,
                skipped=False, vp=vp)


def max_loss_diff(A, B):
    n = min(len(A), len(B))
    return (max(abs(A[i] - B[i]) for i in range(n)), n) if n else (None, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='small', choices=list(CONFIGS))
    ap.add_argument('--gbs', type=int, default=8); ap.add_argument('--mbs', type=int, default=1)
    ap.add_argument('--seq', type=int, default=1024); ap.add_argument('--pp', type=int, default=4)
    ap.add_argument('--gpus', type=int, default=4); ap.add_argument('--iters', type=int, default=100)
    ap.add_argument('--warmup', type=int, default=20); ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--script', default='pretrain_gpt.py')
    ap.add_argument('--data-path', required=True); ap.add_argument('--vocab-file', required=True)
    ap.add_argument('--merge-file', required=True)
    ap.add_argument('--anchor', default='1f1b')
    ap.add_argument('--policies', nargs='+', default=DEFAULT_POLICIES)
    ap.add_argument('--no-fusion', action='store_true',
                    help='isolate: run with grad-accum-fusion OFF (adds --no-gradient-accumulation-fusion)')
    ap.add_argument('--vp', type=int, default=None,
                    help='override VP for VP-policies (default auto-pick smallest valid >=2)')
    ap.add_argument('--factor', type=float, default=3.0,
                    help='pass if max|loss-ref| <= factor * noise_floor')
    a = ap.parse_args()

    anchor = run(a.anchor, a)
    anchor2 = run(a.anchor, a)  # noise floor
    noise_floor, _ = max_loss_diff(anchor['losses'], anchor2['losses'])
    if noise_floor is None:
        raise SystemExit("anchor produced no loss; aborting (check tail above)")
    tol = max(a.factor * noise_floor, 1e-4)

    results = {a.anchor: anchor}
    for pol in a.policies:
        if pol == a.anchor:
            continue
        results[pol] = run(pol, a)

    fusion_tag = 'off' if a.no_fusion else 'on'
    out = {'config': vars(a), 'noise_floor': noise_floor, 'tol': tol,
           'anchor_peak': anchor['peak'], 'runs': results}
    out_name = f'gate_{a.config}_fusion-{fusion_tag}_vp{a.vp or "auto"}_result.json'
    json.dump(out, open(out_name, 'w'), indent=2, default=lambda o: o)

    print("\n" + "=" * 84)
    print(f"STAGE A GATE  native + fusion-{fusion_tag.upper()}  config={a.config} "
          f"gbs={a.gbs} mbs={a.mbs} seq={a.seq} pp={a.pp}"
          + (f"  vp_override={a.vp}" if a.vp else ""))
    print(f"anchor={a.anchor}  noise_floor(max|Δ|)={noise_floor:.3e}  "
          f"tol={tol:.3e} (={a.factor}x floor)")
    print("=" * 84)
    print(f"{'policy':<18}{'vp':>4}{'max|Δloss|':>14}{'Δ/floor':>10}"
          f"{'peak_MB':>10}{'vs anchor':>11}{'status':>9}")
    print("-" * 84)
    ap_peak = anchor['peak']
    all_pass = True
    for pol in [a.anchor] + [p for p in a.policies if p != a.anchor]:
        r = results[pol]
        if r.get('skipped'):
            print(f"{pol:<18}{'-':>4}{'-':>14}{'-':>10}{'-':>10}{'-':>11}{'SKIP':>9}")
            continue
        if r['oom']:
            print(f"{pol:<18}{str(r['vp']):>4}{'-':>14}{'-':>10}{'-':>10}{'-':>11}{'OOM':>9}")
            all_pass = False; continue
        if r['crashed'] or not r['losses']:
            print(f"{pol:<18}{str(r['vp']):>4}{'-':>14}{'-':>10}{'-':>10}{'-':>11}{'ERROR':>9}")
            all_pass = False; continue
        if pol == a.anchor:
            md, ratio, status = 0.0, 0.0, 'ANCHOR'
        else:
            md, _ = max_loss_diff(r['losses'], anchor['losses'])
            ratio = md / noise_floor if noise_floor > 0 else float('inf')
            status = 'PASS' if md <= tol else 'FAIL'
            if status == 'FAIL':
                all_pass = False
        peak_ratio = (r['peak'] / ap_peak) if ap_peak else 0.0
        print(f"{pol:<18}{str(r['vp']):>4}{md:>14.3e}{ratio:>10.2f}"
              f"{r['peak']:>10.0f}{peak_ratio:>10.2f}x{status:>9}")
    print("-" * 84)
    # peak sanity hints for ZB
    for zb, note in [('zb_h1', 'expect ~= anchor (pMB)'),
                     ('zb_h2', 'expect > anchor (~(2p-1)/p x)')]:
        if zb in results and results[zb].get('losses'):
            pr = results[zb]['peak'] / ap_peak if ap_peak else 0
            print(f"  {zb} peak/anchor = {pr:.2f}x  [{note}]")
    print("=" * 84)
    print("STAGE A:", "ALL PASS" if all_pass else "FAILURES PRESENT")
    print("saved:", out_name)


if __name__ == '__main__':
    main()