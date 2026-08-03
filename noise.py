#!/usr/bin/env python3
"""Measure the reproducibility of median_ms, and test whether thin-margin wins survive it.

WHY: 4.2절의 견고성 판정은 반복 오차 하나에 의존한다. 현재 근거는 셀 1개 x 3회(2.22%)뿐이다.

TWO PARTS
  A) 일반 노이즈 — iteration 시간이 다른 셀 3개에서 같은 정책을 N회 반복.
     median_ms의 재현성이 iteration 길이에 따라 달라지는지 본다 (짧은 셀에서 변동이
     컸던 관찰이 있다: small/gbs4에서 1f1b가 세션 간 6% 차이).
  B) 결정적 셀 — 마진이 노이즈 미만인 셀에서 1위와 2위를 각각 N회 반복.
     "1F1B에 견고한 단독 승리가 있는가"는 9/10과 10/10을 가르는 질문이므로 직접 확인한다.

sweep_pp.run_cell을 그대로 쓴다 — warmup 제외, median 추출, worker cleanup이 스윕과
동일해야 CSV 값과 비교 가능하다.

Usage (Megatron-LM root, sweep_pp.py 옆):
  python3 noise.py --data-path ... --vocab-file ... --merge-file ... [--reps 3]
  python3 noise.py ... --part A          # 일반 노이즈만
  python3 noise.py ... --part B          # 결정적 셀만
"""
import argparse
import csv
import statistics as st
from collections import defaultdict

import sweep_pp

# ---- A) 일반 노이즈: iteration 시간 스펙트럼을 커버 ----------------------------
# (model, seq, mbs, gbs, policy, vp) — 이미 측정한 medium/1024/16/1(2.22%)은 제외
NOISE_CELLS = [
    ('small',  1024, 1, 4,  '1f1b', 0),    # ~200 ms   짧은 iteration
    ('medium', 1024, 1, 32, '1f1b', 0),    # ~2000 ms  중간
    ('large',  1024, 1, 64, '1f1b', 0),    # ~4000 ms  긴 iteration
]

# ---- B) 결정적 셀: 마진이 얇았던 곳 -------------------------------------------
# 1F1B의 단독 2승 + chimera의 fragile 1승. 여기서 순서가 뒤집히면 4.2절 판정이 바뀐다.
DECISIVE_CELLS = [
    ('small',  1024, 1, 64),    # 1f1b 승, 마진 0.3%
    ('medium', 2048, 2, 64),    # 1f1b 승, 마진 0.6%
    ('small',  2048, 1, 32),    # chimera 승, 마진 0.9%
]


def load_top2(path):
    """CSV에서 셀별 상위 2개 정책을 (policy, vp, median) 으로 뽑는다."""
    cell = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r['status'] != 'OK' or not r['median_ms']:
            continue
        k = (r['model'], int(r['seq']), int(r['mbs']), int(r['gbs']))
        vp = int(r['vp']) if r['vp'] else 0
        cell[k].append((float(r['median_ms']), r['policy'], vp))
    return {k: sorted(v)[:2] for k, v in cell.items()}


def measure(model, seq, mbs, gbs, pol, vp, a, reps):
    out = []
    for i in range(reps):
        row = sweep_pp.run_cell(model, seq, mbs, gbs, pol, vp, a)
        out.append(float(row['median_ms']) if row['status'] == 'OK' else None)
        print(f"      {row['status']:>7} {row['median_ms']}", flush=True)
        # 가벼운 셀이 ERROR로 죽는 것은 셀 문제가 아니라 환경 붕괴(NVML 사망)의 신호다.
        # 실측: 컨테이너가 device cgroup 권한을 잃으면 모든 런이 ~10초에 초기화 실패한다.
        if row['status'] == 'ERROR' and not sweep_pp._gpu_alive():
            raise SystemExit(
                "ABORT: NVML dead. Restart the container before retrying.")
    return out


def spread(vals):
    v = [x for x in vals if x is not None]
    if len(v) < 2:
        return None
    m = st.mean(v)
    return dict(mean=m, lo=min(v), hi=max(v),
                spread=(max(v) - min(v)) / m * 100,
                dev=max(abs(x - m) for x in v) / m * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-path', required=True)
    ap.add_argument('--vocab-file', required=True)
    ap.add_argument('--merge-file', required=True)
    ap.add_argument('--script', default='pretrain_gpt.py')
    ap.add_argument('--csv', default='sweep_results.csv')
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--part', choices=['A', 'B', 'both'], default='both')
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--measure', type=int, default=80)
    ap.add_argument('--cell-timeout', type=int, default=1800)
    a = ap.parse_args()

    results = []

    if a.part in ('A', 'both'):
        print("=" * 78)
        print(f"PART A — median_ms 재현성 ({a.reps}회 반복)")
        print("=" * 78)
        for (model, seq, mbs, gbs, pol, vp) in NOISE_CELLS:
            tag = f"{model}/{seq} gbs{gbs} mbs{mbs} {pol}"
            print(f"\n  {tag}")
            s = spread(measure(model, seq, mbs, gbs, pol, vp, a, a.reps))
            if s:
                print(f"    -> mean={s['mean']:.1f} range=[{s['lo']:.1f},{s['hi']:.1f}] "
                      f"spread={s['spread']:.2f}% ±{s['dev']:.2f}%")
                results.append((tag, s))
            else:
                print("    -> 측정 실패 (OOM/ERROR)")

        print("\n  " + "-" * 74)
        print(f"  {'cell':<40}{'mean(ms)':>10}{'spread':>9}{'±dev':>8}")
        for tag, s in results:
            print(
                f"  {tag:<40}{s['mean']:>10.1f}{s['spread']:>8.2f}%{s['dev']:>7.2f}%")
        if results:
            worst = max(s['spread'] for _t, s in results)
            print(
                f"\n  => 최대 spread {worst:.2f}%  (기존 측정 medium/1024/16/1 = 2.22%)")
            print(f"     4.2절 판정 임계값 후보: {max(worst, 2.22):.1f}%")

    if a.part in ('B', 'both'):
        print("\n" + "=" * 78)
        print(f"PART B — 얇은 마진 승리가 노이즈를 견디는가 ({a.reps}회 반복)")
        print("=" * 78)
        top2 = load_top2(a.csv)
        for key in DECISIVE_CELLS:
            pair = top2.get(key)
            if not pair or len(pair) < 2:
                print(f"\n  {key}: CSV에 상위 2개가 없음 — 건너뜀")
                continue
            (v1, p1, vp1), (v2, p2, vp2) = pair
            model, seq, mbs, gbs = key
            print(f"\n  {model}/{seq} gbs{gbs} mbs{mbs}")
            print(f"    CSV: 1위 {p1}(vp{vp1}) {v1:.1f} / 2위 {p2}(vp{vp2}) {v2:.1f} "
                  f"= 마진 {(v2-v1)/v1*100:.2f}%")
            print(f"    [{p1}]")
            r1 = measure(model, seq, mbs, gbs, p1, vp1, a, a.reps)
            print(f"    [{p2}]")
            r2 = measure(model, seq, mbs, gbs, p2, vp2, a, a.reps)
            s1, s2 = spread(r1), spread(r2)
            if not (s1 and s2):
                print("    -> 측정 실패")
                continue
            # 구간이 겹치면 순서가 뒤집힐 수 있다 = 단독 승리로 보고할 수 없다
            overlap = not (s1['hi'] < s2['lo'] or s2['hi'] < s1['lo'])
            winner = p1 if s1['mean'] < s2['mean'] else p2
            print(f"    -> {p1}: {s1['mean']:.1f} [{s1['lo']:.1f},{s1['hi']:.1f}]  "
                  f"{p2}: {s2['mean']:.1f} [{s2['lo']:.1f},{s2['hi']:.1f}]")
            print(f"    -> 구간 겹침: {'YES (단독 승리로 보고 불가)' if overlap else 'NO (순서 확정)'}"
                  f"   재측정 승자: {winner}"
                  f"{'  <-- CSV와 다름!' if winner != p1 else ''}")

    print("\n" + "=" * 78)


if __name__ == '__main__':
    main()
