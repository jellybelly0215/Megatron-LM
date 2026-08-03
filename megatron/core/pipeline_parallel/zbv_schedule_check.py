#!/usr/bin/env python3
"""ZB-V schedule static validator (gradient-free correctness check).

Validates the (kind, chunk, mb) action lists produced by
schedule_actions.generate_zb_v_actions against the structural invariants that
any correct zero-bubble V-schedule must satisfy. This checks the SCHEDULE, not
the numerics: if the ordering/dependencies are wrong the gradients cannot be
right; if they are right, the executor only has to move the right tensors
(which we verified separately via send_norm==recv_norm).

Invariants checked
------------------
A. Local completeness/uniqueness: every (kind, chunk, mb) appears exactly once
   per stage, for kind in {F,B,W}, chunk in {0,1}, mb in [0,M).
B. Local F->B->W order: within a stage, for each (chunk, mb),
   index(F) < index(B) < index(W).
C. Cross-stage forward dependency (data flow):
   - chunk0 forward flows UP rank (0 -> p-1): F(0,mb)@stage s needs F(0,mb)@s-1.
   - chunk1 forward flows DOWN rank (p-1 -> 0): F(1,mb)@stage s needs F(1,mb)@s+1.
   - turn at bottom: F(1,mb)@(p-1) needs F(0,mb)@(p-1)  [local V handoff].
   Expressed as: the producer must be schedulable strictly before the consumer
   in a global topological sense (we verify acyclicity of the full graph).
D. Cross-stage backward dependency (mirror of C):
   - chunk1 backward flows UP (0 -> p-1): B(1,mb)@s needs B(1,mb)@s-1.
   - chunk0 backward flows DOWN (p-1 -> 0): B(0,mb)@s needs B(0,mb)@s+1.
   - seed: B(1,mb)@0 needs F(1,mb)@0 (loss at rank0/chunk1).
   - turn at bottom: B(0,mb)@(p-1) needs B(1,mb)@(p-1) [local V handoff back].
E. W needs its own B: W(c,mb)@s needs B(c,mb)@s.
F. Same-stage same-(kind,chunk) microbatch order: action for mb must precede
   mb+1 for F and for B (FIFO per chunk), matching the greedy generator.
G. Global acyclicity: building the union of intra-stage program order + all
   cross-stage data edges yields a DAG (a valid concurrent execution exists).
H. Memory bound: simulate the schedule and assert peak live activations
   (F adds, B releases) never exceeds the configured cap.

Usage:
  python zbv_schedule_check.py --pp 4 --m 8
  python zbv_schedule_check.py --pp 4 --m 1
"""
import argparse
import sys
from collections import defaultdict, deque

from schedule_actions import generate_zb_v_actions


def node_id(kind, chunk, stage, mb):
    return (kind, chunk, stage, mb)


def build_and_check(pp, M, mem_cap=None, verbose=False):
    errors = []
    # per-stage action lists
    seqs = [generate_zb_v_actions(pp, r, M) for r in range(pp)]

    # ---- A. completeness/uniqueness ----
    for s in range(pp):
        seen = defaultdict(int)
        for (k, c, mb) in seqs[s]:
            seen[(k, c, mb)] += 1
        for k in ('F', 'B', 'W'):
            for c in (0, 1):
                for mb in range(M):
                    cnt = seen[(k, c, mb)]
                    if cnt != 1:
                        errors.append(f"[A] stage{s}: {k}{c}.{mb} appears {cnt}x (expected 1)")
        # no extras
        total_expected = 3 * 2 * M
        if len(seqs[s]) != total_expected:
            errors.append(f"[A] stage{s}: {len(seqs[s])} actions (expected {total_expected})")

    # position index within each stage
    pos = []  # pos[s][(k,c,mb)] = index
    for s in range(pp):
        d = {}
        for i, (k, c, mb) in enumerate(seqs[s]):
            d[(k, c, mb)] = i
        pos.append(d)

    # ---- B. local F->B->W order ----
    for s in range(pp):
        for c in (0, 1):
            for mb in range(M):
                f = pos[s].get(('F', c, mb))
                b = pos[s].get(('B', c, mb))
                w = pos[s].get(('W', c, mb))
                if None in (f, b, w):
                    continue  # already reported in A
                if not (f < b < w):
                    errors.append(f"[B] stage{s} chunk{c} mb{mb}: order F={f} B={b} W={w} "
                                  f"(need F<B<W)")

    # ---- F. per-chunk FIFO over microbatches (F and B) ----
    for s in range(pp):
        for c in (0, 1):
            for k in ('F', 'B'):
                idxs = [pos[s].get((k, c, mb)) for mb in range(M)]
                if any(x is None for x in idxs):
                    continue
                if idxs != sorted(idxs):
                    errors.append(f"[F] stage{s} chunk{c} {k}: microbatch order not FIFO: {idxs}")

    # ---- build global dependency graph ----
    # nodes: (k,c,s,mb). edges: prerequisite -> dependent
    edges = defaultdict(set)
    nodes = set()
    for s in range(pp):
        for (k, c, mb) in seqs[s]:
            nodes.add(node_id(k, c, s, mb))

    def add_edge(u, v, tag):
        if u in nodes and v in nodes:
            edges[u].add(v)
        else:
            # a referenced node doesn't exist -> structural error
            if u not in nodes:
                errors.append(f"[{tag}] missing prerequisite node {u} for {v}")

    # intra-stage program order (the actual executed order is a hard constraint)
    for s in range(pp):
        for i in range(len(seqs[s]) - 1):
            k0, c0, m0 = seqs[s][i]
            k1, c1, m1 = seqs[s][i + 1]
            edges[node_id(k0, c0, s, m0)].add(node_id(k1, c1, s, m1))

    # C. forward data edges
    for mb in range(M):
        for s in range(pp):
            # chunk0 up: needs s-1
            if s > 0:
                add_edge(node_id('F', 0, s - 1, mb), node_id('F', 0, s, mb), 'C')
            # chunk1 down: needs s+1
            if s < pp - 1:
                add_edge(node_id('F', 1, s + 1, mb), node_id('F', 1, s, mb), 'C')
        # turn at bottom stage p-1: chunk1 forward needs chunk0 forward (local handoff)
        add_edge(node_id('F', 0, pp - 1, mb), node_id('F', 1, pp - 1, mb), 'C')

    # D. backward data edges
    for mb in range(M):
        # seed: loss at rank0/chunk1
        add_edge(node_id('F', 1, 0, mb), node_id('B', 1, 0, mb), 'D')
        for s in range(pp):
            # chunk1 backward up: needs s-1
            if s > 0:
                add_edge(node_id('B', 1, s - 1, mb), node_id('B', 1, s, mb), 'D')
            # chunk0 backward down: needs s+1
            if s < pp - 1:
                add_edge(node_id('B', 0, s + 1, mb), node_id('B', 0, s, mb), 'D')
        # turn at bottom: chunk0 backward needs chunk1 backward (local handoff back)
        add_edge(node_id('B', 1, pp - 1, mb), node_id('B', 0, pp - 1, mb), 'D')

    # E. W needs its B
    for s in range(pp):
        for c in (0, 1):
            for mb in range(M):
                add_edge(node_id('B', c, s, mb), node_id('W', c, s, mb), 'E')

    # ---- G. acyclicity (Kahn) ----
    indeg = defaultdict(int)
    for u in edges:
        for v in edges[u]:
            indeg[v] += 1
    q = deque([n for n in nodes if indeg[n] == 0])
    topo_count = 0
    while q:
        u = q.popleft()
        topo_count += 1
        for v in edges[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if topo_count != len(nodes):
        errors.append(f"[G] dependency graph has a CYCLE: only {topo_count}/{len(nodes)} "
                      f"nodes topologically ordered -> schedule is deadlock/incorrect")

    # ---- H. memory simulation per stage ----
    # F(0,*) and F(1,*) each hold one activation until their B releases it.
    if mem_cap is None:
        mem_cap = 2 * pp  # zbv default used by generator
    for s in range(pp):
        live = 0
        peak = 0
        for (k, c, mb) in seqs[s]:
            if k == 'F':
                live += 1
                peak = max(peak, live)
            elif k == 'B':
                live -= 1  # B consumes the activation (then W uses stored input)
        if peak > mem_cap:
            errors.append(f"[H] stage{s}: peak live activations {peak} > cap {mem_cap}")
        if verbose:
            print(f"  stage{s}: peak_live={peak} cap={mem_cap}")

    return errors, seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pp', type=int, default=4)
    ap.add_argument('--m', type=int, default=8)
    ap.add_argument('--cap', type=int, default=None)
    ap.add_argument('--show', action='store_true')
    args = ap.parse_args()

    errors, seqs = build_and_check(args.pp, args.m, args.cap, verbose=args.show)

    if args.show:
        print(f"=== ZB-V actions (PP={args.pp}, M={args.m}) ===")
        for s in range(args.pp):
            line = ' '.join(f"{k}{c}.{mb}" for (k, c, mb) in seqs[s])
            print(f"  stage{s}: {line}")
        print()

    if errors:
        print(f"FAIL: {len(errors)} invariant violation(s)")
        for e in errors:
            print("  " + e)
        sys.exit(1)
    else:
        print(f"PASS: ZB-V schedule (PP={args.pp}, M={args.m}) satisfies all invariants "
              f"(A completeness, B F<B<W, C/D data-flow, E W-after-B, F FIFO, "
              f"G acyclic, H memory<=cap)")
        sys.exit(0)


if __name__ == '__main__':
    main()