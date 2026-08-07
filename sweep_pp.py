#!/usr/bin/env python3
"""Motivation sweep: grid over (model, seq, gbs, mbs, policy, vp), append to CSV.

For each cell runs ONE torchrun subprocess (one policy), parses per-iter latency
+ peak mem + OOM, writes a CSV row. Resumes by skipping cells already in the CSV.

Grid:
  models: small medium large xl 2.7b
  seq:    1024 2048
  batch:  (mbs,gbs) pairs given below (M=gbs/mbs always multiple of PP)
  policies: gpipe, 1f1b (vp=-, one run) ; interleaved_1f1b, looped_bfs (each valid vp)

Usage:
  nohup python sweep_pp.py \
      --data-path /autopp/data/common_pile/my-gpt3_00_text_document \
      --vocab-file /autopp/data/common_pile/bpe/vocab.json \
      --merge-file /autopp/data/common_pile/bpe/merges.txt \
      --out sweep_results.csv > sweep.log 2>&1 &
"""
import argparse
import csv
import os
import re
import statistics
import subprocess
import sys
import time
import itertools

PP = 4
CONFIGS = {
    'small':  dict(layers=12, hidden=768,  heads=12),
    'medium': dict(layers=24, hidden=1024, heads=16),
    'large':  dict(layers=24, hidden=1536, heads=16),
    # heads=16 (2048/24 non-integer; keep d_head=128)
    'xl':     dict(layers=24, hidden=2048, heads=16),
    '2.7b':   dict(layers=32, hidden=2560, heads=32),
}
MODELS = ['small', 'medium', 'large', 'xl', '2.7b']

SEQS = [1024, 2048]
# (mbs, gbs) pairs from the user's plan; M=gbs/mbs, all multiples of PP=4
BATCH = []
for gbs in [4, 8, 16, 32, 64]:
    BATCH.append((1, gbs))
for gbs in [8, 16, 32, 64]:
    BATCH.append((2, gbs))
for gbs in [16, 32, 64]:
    BATCH.append((4, gbs))
for gbs in [32, 64]:
    BATCH.append((8, gbs))
for gbs in [64]:
    BATCH.append((16, gbs))

NONVP_POLICIES = ['gpipe', '1f1b']
VP_POLICIES = ['interleaved_1f1b', 'looped_bfs']
# Zero-bubble policies.
#  - ZB-H1 / ZB-H2: single-chunk (non-interleaved executor, len(model)==1), so they
#    take NO --num-layers-per-virtual-pipeline-stage, exactly like gpipe/1f1b.
#  - ZB-V: V-shape, ALWAYS 2 model chunks (asserts len(model)==2), so it always needs
#    --num-layers-per-virtual-pipeline-stage = layers//(PP*2) and requires
#    layers % (PP*2) == 0.
# All three defer wgrad via WeightGradStore, whose _wgrad closure asserts
# gradient_accumulation_fusion is ON. For a fair comparison we therefore enable
# fusion for EVERY policy (see build_cmd), so the only thing that varies across
# rows is the pipeline schedule itself, not the wgrad GEMM path.
DYNAPIPE_POLICIES = ['dynapipe_wfc', '1f1b_bw']
ZBH_POLICIES = ['zb_h1', 'zb_h2']   # non-VP, vp=0 (N/A)
ZBV_POLICY = 'zb_v'                  # fixed VP=2
ZBV_VP = 2
VSHAPE_POLICIES = ['v_min', 'v_half']
# Chimera (Li & Hoefler, SC'21): bidirectional pipelines, TWO MODEL REPLICAS.
#  - Condition is layers % PP == 0 only, NOT layers % (PP*2) like the V-shape
#    family: a chimera chunk is a FULL pipeline stage, not half of one. Chimera
#    is therefore the only 2-chunk policy that can run 'small' (12 layers).
#  - M % PP == 0 is required (the basic scheduling unit is D microbatches, split
#    D/2 down + D/2 up); the grid already enforces that for every policy.
#  - Costs 2*M_theta weights (paper Table 2), so expect more OOM at large
#    configs. That is the scheme's stated trade-off, not an implementation bug.
CHIMERA_POLICY = 'chimera'
CHIMERA_VP = 2
# BitPipe (Wu, Chen, Yu, AAAI'25): TWO MODEL REPLICAS, each a 2*PP-stage V
# pipeline -> FOUR model chunks per rank.
#  - Layer condition is layers % (PP*2) == 0, the SAME as the V-shape family and
#    STRICTER than chimera's layers % PP == 0: a BitPipe chunk is HALF a stage
#    (L/(2*PP)), so 'small' (12 layers) cannot run it even though chimera can.
#    It is therefore yielded inside the V-shape block, not chimera's.
#  - vp_size is 4, but the divisibility is on 2*PP, not 4*PP: the four chunks are
#    2 replicas x 2 V chunks, and both replicas span the same layer range.
#  - Costs 2*M_theta weights like chimera, and exactly 2x chimera's p2p volume
#    (4(D-1) cross-device messages per microbatch vs 2(D-1)); expect OOM in
#    roughly chimera's cells and a comm penalty on this TCP box.
TESSEL_POLICY = 'tessel_x'
TESSEL_MEM8 = 'tessel_x_mem8'
TESSEL_VP = CHIMERA_VP
TESSEL_MIN_M = 8          # 2 * NR of xshape_p4_b2_mem8.json
BITPIPE_POLICY = 'bitpipe'
BITPIPE_VP = 4
# Ablation label: identical schedule, eager gradient sync OFF (paper Fig 5a).
# A separate policy string keeps the CSV key distinct; POLICY_ENV maps it back to
# PIPELINE_SCHEDULE=bitpipe plus the kill-switch.
BITPIPE_NOEAGER = 'bitpipe_noeager'
BITPIPE_POLICIES = (BITPIPE_POLICY, BITPIPE_NOEAGER)
# Extra env per policy LABEL (applied after PIPELINE_SCHEDULE=pol, so it can
# override it). Lets one label mean "same schedule, one knob flipped".
POLICY_ENV = {
    BITPIPE_NOEAGER: dict(PIPELINE_SCHEDULE=BITPIPE_POLICY,
                          BITPIPE_EAGER_SYNC='0'),
    TESSEL_POLICY: dict(PIPELINE_SCHEDULE='tessel_x',
                        TESSEL_MEM_BUDGET='4', TESSEL_BSPAN='2'),
    TESSEL_MEM8:   dict(PIPELINE_SCHEDULE='tessel_x',
                        TESSEL_MEM_BUDGET='8', TESSEL_BSPAN='2'),
}
DUALPIPEV_POLICY = 'dualpipev'
DUALPIPEV_VP = 2
DUALPIPEV_MIN_M = PP * 2
ZB_POLICIES = set(ZBH_POLICIES) | {ZBV_POLICY}
HANAYO_POLICY = 'hanayo'

# Policies this invocation should (re)run; None = the whole grid.
# This pass adds BitPipe only: the other ten policies' rows already exist and
# must not be re-measured (their numbers are what the paper's tables cite).
# Flip to [BITPIPE_NOEAGER] for the eager-sync ablation -- and consider trimming
# MODELS/BATCH first, since the measured overlap window is O(PP) compute nodes
# and independent of M, so the ablation only needs a few representative cells.
RERUN_POLICIES = ['dynapipe_wfc']

ITER_RE = re.compile(r'elapsed time per iteration \(ms\):\s*([\d.]+)')
MEM_RE = re.compile(r'max allocated:\s*([\d.]+)')
OOM_RE = re.compile(
    r'out of memory|CUDA out of memory|OutOfMemoryError|Failed to CUDA calloc',
    re.I)
# Optional Megatron-side instrumentation. Emit ONE line per schedule build:
#   print(f"[PP-SCHED-BUILD] policy={pol} M={M} ms={elapsed_ms:.2f}", flush=True)
# Absent -> sched_ms is recorded as '' and nothing else changes.
SCHED_RE = re.compile(r'\[PP-SCHED-BUILD\][^\n]*?ms=([\d.]+)')

# Search-cost columns (appended; never reorder or remove existing ones):
#   wall_s     total wall clock of the cell subprocess. The honest cost of
#              EVALUATING ONE CANDIDATE, which is what a chooser pays per
#              config it profiles.
#   startup_s  wall_s minus measured iteration time = fixed per-candidate
#              overhead (torchrun spawn, NCCL rendezvous, model build, data
#              loader). A chooser that profiles N candidates pays N * this,
#              and N is proportional to the size of the policy axis -- so this
#              cost lands on the policy-aware side, not on the baselines'.
#   n_iters    how many per-iteration samples were parsed. Needed to interpret
#              e2e_s and to detect truncated cells.
#   sched_ms   cumulative schedule-builder time inside the run. This is the
#              cost that the lru_cache fix suppressed; recording it keeps the
#              suppression auditable instead of invisible.
CSV_FIELDS = ['model', 'seq', 'gbs', 'mbs', 'M', 'policy', 'vp',
              'median_ms', 'mean_ms', 'e2e_s', 'peak_MB', 'status',
              'wall_s', 'startup_s', 'n_iters', 'sched_ms']


def hanayo_waves(layers):
    """Valid vp = 2W values, i.e. the even wave-compatible chunk counts."""
    return [vp for vp in vp_candidates(layers) if vp % 2 == 0]


def vp_candidates(layers):
    return [vp for vp in range(2, layers // PP + 1) if layers % (PP * vp) == 0]


def cells():
    """Yield every (model, seq, mbs, gbs, policy, vp) to run."""
    for model in MODELS:
        layers = CONFIGS[model]['layers']
        vps = vp_candidates(layers)
        for seq in SEQS:
            for (mbs, gbs) in BATCH:
                M = gbs // mbs
                if M % PP != 0 or M < PP:
                    continue  # need M multiple of PP and >= PP for a full pipeline
                for pol in NONVP_POLICIES:
                    yield (model, seq, mbs, gbs, M, pol, 0)   # vp=0 means N/A
                for pol in ZBH_POLICIES:
                    # ZB-H1/H2: non-VP, vp=0
                    yield (model, seq, mbs, gbs, M, pol, 0)
                for pol in DYNAPIPE_POLICIES:
                    # wait-free-cyclic: non-VP, vp=0, same as ZB-H1/H2 shape
                    yield (model, seq, mbs, gbs, M, pol, 0)
                # ZB-V: fixed 2 chunks; needs layers divisible by PP*2.
                for vp in hanayo_waves(layers):
                    yield (model, seq, mbs, gbs, M, HANAYO_POLICY, vp)
                if layers % (PP * ZBV_VP) == 0:
                    yield (model, seq, mbs, gbs, M, ZBV_POLICY, ZBV_VP)
                    for pol in VSHAPE_POLICIES:              # ← 추가: v_min, v_half
                        yield (model, seq, mbs, gbs, M, pol, ZBV_VP)
                    # BitPipe shares the V-shape layer condition (a chunk is
                    # L/(2*PP)), so it belongs HERE and not in chimera's block.
                    for pol in BITPIPE_POLICIES:
                        yield (model, seq, mbs, gbs, M, pol, BITPIPE_VP)
                    # DualPipeV shares the V-shape LAYER condition above but adds
                    # a MICROBATCH one, so it is gated here rather than by
                    # widening the enclosing `if`: zb_v / v_min / v_half / bitpipe
                    # must keep running at M=4.
                    if M >= DUALPIPEV_MIN_M:
                        yield (model, seq, mbs, gbs, M, DUALPIPEV_POLICY,
                               DUALPIPEV_VP)
                    # M=4 (== PP) is skipped: step_4 = -3, structurally
                    # impossible for this schedule, NOT an implementation limit.
                    # That drops 40 of the V-shape family's 120 cells -- and with
                    # them the ONLY mbs=16 cells, so the large-message end of the
                    # activation axis is not covered for this policy. Must be
                    # stated as a coverage constraint when judging, exactly like
                    # bitpipe's `small` exclusion.
                # Chimera: weaker layer condition, so NOT nested in the block
                # above -- it also covers models where layers % (PP*2) != 0.
                if layers % PP == 0:
                    yield (model, seq, mbs, gbs, M, CHIMERA_POLICY, CHIMERA_VP)
                    if M >= TESSEL_MIN_M:
                        yield (model, seq, mbs, gbs, M, TESSEL_POLICY, TESSEL_VP)
                for pol in VP_POLICIES:
                    for vp in vps:
                        yield (model, seq, mbs, gbs, M, pol, vp)


def build_cmd(model, seq, mbs, gbs, pol, vp, a):
    c = CONFIGS[model]
    env = dict(os.environ)
    env.update(NCCL_P2P_DISABLE='1', NCCL_SHM_DISABLE='1',
               PIPELINE_SCHEDULE=pol)
    # Label -> real schedule + knobs (e.g. bitpipe_noeager). Applied AFTER
    # PIPELINE_SCHEDULE=pol so it can override it.
    env.update(POLICY_ENV.get(pol, {}))
    # Popped for EVERY policy, and it matters most for bitpipe: with
    # CUDA_DEVICE_MAX_CONNECTIONS=1 all kernels share one hardware queue, which
    # serialises the async replica all-reduce against compute and makes the
    # eager-sync ablation measure nothing.
    env.pop('CUDA_DEVICE_MAX_CONNECTIONS', None)  # TP=1: unnecessary
    cmd = [
        'torchrun', f'--nproc_per_node={PP}', a.script,
        '--num-layers', str(c['layers']),
        '--hidden-size', str(c['hidden']),
        '--num-attention-heads', str(c['heads']),
        '--seq-length', str(seq), '--max-position-embeddings', str(seq),
        '--pipeline-model-parallel-size', str(
            PP), '--tensor-model-parallel-size', '1',
        '--micro-batch-size', str(mbs), '--global-batch-size', str(gbs),
        '--train-iters', str(a.warmup + a.measure), '--log-interval', '1',
        '--eval-interval', '1000000', '--eval-iters', '0', '--split', '100,0,0',
        '--lr', '1e-4',
        '--data-path', a.data_path, '--vocab-file', a.vocab_file,
        '--merge-file', a.merge_file, '--tokenizer-type', 'GPT2BPETokenizer',
        '--no-masked-softmax-fusion', '--bf16',
        # Unify transformer impl across ALL policies. ZB-V hangs under the default
        # TransformerEngine path (its setup_embeddings_and_output_layer all-reduce
        # collides with the V-shape embedding/output-on-rank0 layout), and was
        # implemented/verified on the 'local' impl. Since transformer-impl strongly
        # affects iteration time (TE fuses kernels), mixing impls would confound the
        # cross-policy comparison. All 6 non-ZBV policies were sanity-checked OK on
        # 'local', so we pin every policy to 'local' -> the only varying factor is
        # the pipeline schedule.
        '--transformer-impl', 'local',
        '--untie-embeddings-and-output-weights',
    ]
    # Fair comparison: keep ALL configuration identical across policies and vary
    # ONLY the schedule. Zero-bubble policies REQUIRE gradient_accumulation_fusion
    # (the deferred-wgrad closure asserts it), so we enable fusion for every policy
    # rather than toggling it per-policy -- otherwise ZB vs non-ZB would differ in
    # the wgrad GEMM path, not just the pipeline schedule, confounding the result.
    # (No --no-gradient-accumulation-fusion is passed for any policy.)
    # Virtual-pipeline chunking:
    #  - interleaved_1f1b / looped_bfs: vp chunks (vp from candidate list)
    #  - zb_v: ALWAYS 2 chunks (V-shape); vp passed in as ZBV_VP
    #  - zb_h1 / zb_h2 / gpipe / 1f1b: single chunk, no flag
    if pol in VP_POLICIES:
        cmd += ['--num-layers-per-virtual-pipeline-stage',
                str(c['layers'] // (PP * vp))]
    elif pol in (CHIMERA_POLICY, TESSEL_POLICY):
        # Must be --num-virtual-stages-per-pipeline-rank, NOT
        # --num-layers-per-virtual-pipeline-stage. The latter derives
        # vp_size = layers // (PP * n), which cannot express vp=2 when
        # layers % (PP*2) != 0 (small: 12 layers -> n would be 1.5). It is also
        # the wrong quantity: a chimera chunk holds layers//PP, and
        # get_num_layers_to_build already overrides that. Every verified chimera
        # run used this flag.
        cmd += ['--num-virtual-stages-per-pipeline-rank', str(CHIMERA_VP)]
    elif pol in BITPIPE_POLICIES:
        # Same reasoning as chimera: --num-layers-per-virtual-pipeline-stage
        # derives vp_size = layers // (PP * n) and is the wrong quantity here.
        # A BitPipe chunk holds layers//(2*PP), which
        # get_num_layers_to_build overrides; what mcore needs told is only the
        # CHUNK COUNT. Passing the other flag would silently build vp=2.
        cmd += ['--num-virtual-stages-per-pipeline-rank', str(BITPIPE_VP)]
    elif pol in (ZBV_POLICY, *VSHAPE_POLICIES, DUALPIPEV_POLICY):
        cmd += ['--num-layers-per-virtual-pipeline-stage',
                str(c['layers'] // (PP * ZBV_VP))]
    elif pol == HANAYO_POLICY:
        cmd += ['--num-layers-per-virtual-pipeline-stage',
                str(c['layers'] // (PP * vp))]
    return cmd, env


def vp_field(pol, vp):
    """CSV vp value: numeric for chunked policies (interleaved/looped_bfs/zb_v),
    empty for single-chunk policies (gpipe/1f1b/zb_h1/zb_h2)."""
    if pol in VP_POLICIES or pol in (ZBV_POLICY, *VSHAPE_POLICIES,
                                     CHIMERA_POLICY, TESSEL_POLICY, TESSEL_MEM8, *BITPIPE_POLICIES, DUALPIPEV_POLICY, HANAYO_POLICY):
        return vp
    return ''


def _cleanup_workers():
    """Kill any leftover torchrun/pretrain workers between cells.

    A crashed or OOM'd cell can leave rank workers alive holding the GPUs; the
    NEXT torchrun then hangs at NCCL rendezvous (observed: 3 ranks spin at 100%
    while rank0 sits at 0%). We reap them after every cell so each cell starts on
    clean GPUs. Best-effort: ignore errors (e.g. nothing to kill)."""
    for pat in ('pretrain_gpt.py', 'torchrun'):
        try:
            subprocess.run(['pkill', '-9', '-f', pat],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass


def _gpu_alive():
    """NVML이 살아 있고 GPU가 보이는지. 컨테이너가 device cgroup 권한을 잃으면
    nvidia-smi가 'Failed to initialize NVML'로 실패하고, 이후 모든 셀이 초기화
    단계에서 죽어 ERROR로 기록된다 (실측: 130여 셀이 4분에 소진)."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=15)
        return out.returncode == 0 and out.stdout.strip() != ''
    except Exception:
        return False


def run_cell(model, seq, mbs, gbs, pol, vp, a):
    cmd, env = build_cmd(model, seq, mbs, gbs, pol, vp, a)
    iters, peak, oom, crashed, timed_out, tail = [], 0.0, False, False, False, []
    sched_ms = 0.0
    p = None
    t_wall0 = time.monotonic()
    try:
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            # communicate() with timeout reaps the whole stream and enforces a wall
            # clock cap so a hung NCCL rendezvous can't stall the entire sweep.
            out, _ = p.communicate(timeout=a.cell_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            p.kill()
            out, _ = p.communicate()
        for line in (out or '').splitlines():
            tail.append(line)
            tail = tail[-30:]
            if OOM_RE.search(line):
                oom = True
            m = ITER_RE.search(line)
            if m:
                iters.append(float(m.group(1)))
            m = MEM_RE.search(line)
            if m:
                peak = max(peak, float(m.group(1)))
            m = SCHED_RE.search(line)
            if m:
                sched_ms += float(m.group(1))
        rc = p.returncode
        if rc != 0 and not iters and not oom and not timed_out:
            crashed = True
    except Exception:
        crashed = True
    finally:
        # Always reap workers so the next cell starts clean.
        if p is not None and p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass
        _cleanup_workers()
    # After _cleanup_workers so wall_s covers the full cost of occupying the
    # GPUs for this candidate, including teardown.
    wall_s = time.monotonic() - t_wall0
    steady = iters[a.warmup:] if len(iters) > a.warmup else []
    if oom:
        status, med, mean, e2e = 'OOM', '', '', ''
    elif timed_out and not steady:
        status, med, mean, e2e = 'TIMEOUT', '', '', ''
        print(''.join(tail[-10:]), flush=True)
    elif crashed or not steady:
        status, med, mean, e2e = 'ERROR', '', '', ''
        if crashed:
            print(''.join(tail[-10:]), flush=True)
    else:
        status = 'OK'
        med = round(statistics.median(steady), 1)
        mean = round(statistics.mean(steady), 1)
        e2e = round(sum(iters) / 1000, 1)
    return dict(model=model, seq=seq, gbs=gbs, mbs=mbs, M=gbs//mbs, policy=pol,
                vp=vp_field(pol, vp),
                median_ms=med, mean_ms=mean, e2e_s=e2e,
                peak_MB=(round(peak) if peak else ''), status=status,
                wall_s=round(wall_s, 1),
                startup_s=round(max(0.0, wall_s - sum(iters) / 1000.0), 1),
                n_iters=len(iters),
                sched_ms=(round(sched_ms, 1) if sched_ms else ''))


def _migrate_csv(path, fields):
    """Bring an older CSV up to the current CSV_FIELDS.

    WHY THIS IS REQUIRED: csv.DictWriter does not inspect the header of the
    file it appends to. It writes values positionally against the fieldnames it
    was constructed with. Appending 16-column rows to a file whose header has
    12 columns therefore produces a CSV that is silently misaligned from that
    row onward -- no exception, no warning, and every downstream fit reads
    garbage. Same failure class as the schedule-builder bias: correct-looking
    output, wrong numbers.

    Returns True if the file was rewritten.
    """
    with open(path, newline='') as f:
        rd = csv.DictReader(f)
        old = rd.fieldnames or []
        if old == list(fields):
            return False
        unknown = [c for c in old if c not in fields]
        if unknown:
            raise SystemExit(
                f"{path} has columns absent from CSV_FIELDS: {unknown}. "
                f"Refusing to migrate -- that would drop measured data. "
                f"Add them to CSV_FIELDS or point --out at a new file.")
        rows = list(rd)
    tmp = path + '.migrating'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, restval='')
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})
    os.replace(path, path + '.pre-searchcost.bak')
    os.replace(tmp, path)
    return True


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for row in csv.DictReader(f):
                done.add((row['model'], row['seq'], row['gbs'], row['mbs'],
                          row['policy'], row['vp']))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-path', required=True)
    ap.add_argument('--vocab-file', required=True)
    ap.add_argument('--merge-file', required=True)
    ap.add_argument('--script', default='pretrain_gpt.py')
    ap.add_argument('--out', default='sweep_results.csv')
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--measure', type=int, default=80)
    ap.add_argument('--cell-timeout', type=int, default=1200,
                    help="wall-clock seconds per cell before it is killed as a "
                         "hang (default 1200s=20min). Large models with many "
                         "measure iters may need more.")
    a = ap.parse_args()

    all_cells = list(cells())
    new_file = not os.path.exists(a.out)
    # Must run BEFORE load_done and before opening in append mode.
    if not new_file and _migrate_csv(a.out, CSV_FIELDS):
        print(f"migrated {a.out} to the current schema "
              f"(backup: {a.out}.pre-searchcost.bak)", flush=True)
    done = load_done(a.out)
    f = open(a.out, 'a', newline='')
    w = csv.DictWriter(f, fieldnames=CSV_FIELDS, restval='',
                       extrasaction='ignore')
    if new_file:
        w.writeheader()
        f.flush()

    total = len(all_cells)
    # BUG FIX: this was never initialised, so the FIRST cell to report ERROR
    # raised UnboundLocalError and killed the sweep instead of tripping the
    # 3-strike abort guard. It only stayed hidden because no ERROR occurred after
    # the guard was added.
    consecutive_err = 0
    print(f"total cells: {total} | already done: {len(done)}", flush=True)
    for i, (model, seq, mbs, gbs, M, pol, vp) in enumerate(all_cells, 1):
        # Scope of this run: the three policies whose median_ms carried the
        # per-iteration schedule-generation cost (up to 1.2 s at M=64, now
        # cached via lru_cache), plus the new chimera rows. The other six never
        # called the cached builders, so their numbers stand.
        # Set to None to run the full grid again.
        if RERUN_POLICIES is not None and pol not in RERUN_POLICIES:
            continue
        key = (model, str(seq), str(gbs), str(mbs), pol,
               str(vp_field(pol, vp)))
        if key in done:
            continue
        tag = f"{model} seq{seq} gbs{gbs} mbs{mbs} M{M} {pol}" + (
            f" vp{vp}" if vp_field(pol, vp) != '' else "")
        print(f"\n[{i}/{total}] {tag}", flush=True)
        row = run_cell(model, seq, mbs, gbs, pol, vp, a)
        w.writerow(row)
        f.flush()
        print(
            f"   -> {row['status']} median={row['median_ms']} peak={row['peak_MB']}", flush=True)

        # OOM은 정당한 결과이므로 세지 않는다. ERROR 연속은 셀 문제가 아니라 환경
        # 붕괴(NVML 사망, GPU 점유 잔존)의 신호다.
        if row['status'] == 'ERROR':
            consecutive_err += 1
            if consecutive_err >= 3 or not _gpu_alive():
                print(f"ABORT after {consecutive_err} consecutive ERROR "
                      f"(gpu_alive={_gpu_alive()}). Remaining cells would be "
                      f"recorded as bogus failures.", flush=True)
                break
        else:
            consecutive_err = 0
    f.close()
    print("\nSWEEP COMPLETE", flush=True)


if __name__ == '__main__':
    main()
