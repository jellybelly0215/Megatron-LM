#!/usr/bin/env python3
import argparse, json, os, re, statistics, subprocess

CONFIGS = {
    'small':  dict(layers=12, hidden=768,  heads=12),
    'medium': dict(layers=24, hidden=1024, heads=16),
    'large':  dict(layers=24, hidden=1536, heads=16),
    'xl':     dict(layers=24, hidden=2048, heads=16),
    '2.7b':   dict(layers=32, hidden=2560, heads=32),
}
LOSS_RE = re.compile(r'lm loss:\s*([-\d.]+[Ee][+-][\d]+)')
ITER_RE = re.compile(r'elapsed time per iteration \(ms\):\s*([\d.]+)')
MEM_RE  = re.compile(r'max allocated:\s*([\d.]+)')
OOM_RE  = re.compile(r'out of memory|CUDA out of memory|OutOfMemoryError', re.I)

def build_cmd(a, fusion):
    c = CONFIGS[a.config]
    env = dict(os.environ)
    env.update(NCCL_P2P_DISABLE='1', NCCL_SHM_DISABLE='1', PIPELINE_SCHEDULE='1f1b')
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
    if not fusion:
        cmd.append('--no-gradient-accumulation-fusion')
    return cmd, env

def run(a, fusion, label):
    cmd, env = build_cmd(a, fusion)
    has = '--no-gradient-accumulation-fusion' in cmd
    print(f"\n[RUN {label}] gradient_accumulation_fusion={'ON' if fusion else 'OFF'} "
          f"(--no-gaf present: {has})", flush=True)
    losses, iters, peak, oom, crashed, tail = [], [], 0.0, False, False, []
    try:
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            tail.append(line); tail = tail[-40:]
            if OOM_RE.search(line): oom = True
            m = LOSS_RE.search(line)
            if m: losses.append(float(m.group(1)))
            m = ITER_RE.search(line)
            if m: iters.append(float(m.group(1)))
            m = MEM_RE.search(line)
            if m: peak = max(peak, float(m.group(1)))
        rc = p.wait()
        if rc != 0 and not iters and not oom: crashed = True
    except Exception:
        crashed = True
    if crashed or oom or not losses:
        print("  !! no loss produced. tail:"); print(''.join(tail[-15:]), flush=True)
    print(f"  captured {len(losses)} loss / {len(iters)} latency, peak={peak:.0f}MB, "
          f"oom={oom}, crashed={crashed}", flush=True)
    return dict(losses=losses, iters=iters, peak=peak, oom=oom, crashed=crashed)

def med_steady(it, w):
    s = it[w:] if len(it) > w else []
    return statistics.median(s) if s else None

def loss_diff(A, B):
    n = min(len(A), len(B))
    if n == 0: return None
    d = [abs(A[i]-B[i]) for i in range(n)]
    return dict(n=n, first=d[0], maxd=max(d), final=d[-1],
                final_rel=(d[-1]/abs(B[n-1]) if B[n-1] else 0.0))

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
    ap.add_argument('--noise-floor', action='store_true')
    a = ap.parse_args()

    off = run(a, False, 'OFF'); on = run(a, True, 'ON')
    off2 = run(a, False, 'OFF#2') if a.noise_floor else None
    json.dump({'config': vars(a), 'off': off, 'on': on, 'off2': off2},
              open('compare_fusion_result.json','w'), indent=2)

    print("\n" + "="*72)
    print(f"FUSION COMPARISON 1f1b config={a.config} gbs={a.gbs} mbs={a.mbs} "
          f"seq={a.seq} pp={a.pp} iters={a.iters} seed={a.seed}")
    print("="*72)
    m_off, m_on = med_steady(off['iters'], a.warmup), med_steady(on['iters'], a.warmup)
    fl_off = off['losses'][-1] if off['losses'] else None
    fl_on  = on['losses'][-1] if on['losses'] else None
    print(f"{'':<14}{'median_ms':>12}{'peak_MB':>12}{'final_loss':>16}")
    print(f"{'OFF':<14}{(f'{m_off:.1f}' if m_off else '-'):>12}{off['peak']:>12.0f}"
          f"{(f'{fl_off:.6e}' if fl_off else '-'):>16}")
    print(f"{'ON':<14}{(f'{m_on:.1f}' if m_on else '-'):>12}{on['peak']:>12.0f}"
          f"{(f'{fl_on:.6e}' if fl_on else '-'):>16}")
    if m_off and m_on:
        print(f"  latency: ON is {(m_off-m_on)/m_off*100:+.1f}% vs OFF (negative = ON slower)")
    d = loss_diff(on['losses'], off['losses'])
    if d:
        print(f"\nloss drift OFF->ON over {d['n']} iters:")
        print(f"  iter1|Δ|={d['first']:.3e}  max|Δ|={d['maxd']:.3e}  "
              f"final|Δ|={d['final']:.3e}  final_rel={d['final_rel']:.3e}")
    if off2:
        nf = loss_diff(off['losses'], off2['losses'])
        if nf:
            print(f"noise floor OFF vs OFF#2 (same seed): max|Δ|={nf['maxd']:.3e}")
            if d:
                v = ("WITHIN noise floor" if d['maxd'] <= nf['maxd']*2
                     else "ABOVE noise floor (systematic)")
                print(f"  -> OFF->ON drift is {v}")
    print("="*72); print("saved: compare_fusion_result.json")

if __name__ == '__main__':
    main()