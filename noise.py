#!/usr/bin/env python3
"""Measure the reproducibility of median_ms, and calibrate the floor tolerance.

WHY: 논지의 주 지표가 floor("최적과 노이즈 안에서 구분 불가")로 바뀌었으므로,
tolerance 가 방법론의 근거다. Part A 는 그것을 쟀고, Part B 는 그것이 판별자로
작동하는지 확인한다.

TWO PARTS
  A) 일반 노이즈 — iteration 시간이 다른 셀 3개에서 같은 정책을 N회 반복.
     [완료, noise_partA.log] 결과를 절대값으로 환산하면:
         209.4 ms -> spread 6.2 ms (2.96%)
        2088.5 ms -> spread 24.1 ms (1.15%)
        4154.5 ms -> spread 24.1 ms (0.58%)
     즉 절대 노이즈가 ~24 ms 에서 포화한다. NOISE_MODEL 이 이 형태다.

  B) 경계 검증 — tolerance 가 순서를 실제로 판별하는지. 마진/tol 이 << 1 인 셀에서는
     순서가 흔들려야 하고, >> 1 인 셀에서는 확정되어야 한다. 양쪽이 다 나와야
     검사가 의미를 갖는다 (음성·양성 대조군).

  ==> Part B 의 질문이 예전과 다르다. 이전 버전은 "1F1B 에 견고한 단독 승리가
      있는가"(9/10 vs 10/10)를 가르려고 마진이 얇은 셀 3개를 뽑았다. 그 질문은
      현재 논지에 없다 — 최강 정책조차 43/89 이고, 경계 셀 4개가 전부 뒤집혀도
      결론이 유지된다. 지금 Part B 는 판정이 아니라 임계값 검증이다.

WHY PAIRED / INTERLEAVED (A,B,A,B,A,B 이고 AAA,BBB 가 아닌 이유)
  Part A 로그의 마지막 줄에서 same cell / same policy 가
      CSV 2985.3  ->  재측정 3089.1   (+3.48%)
  였다. 그 길이 셀의 세션 내 spread 는 0.58~1.15% 이므로 세션 간 drift 가 3배
  크다는 뜻이다 (n=1, 미확정).

  이게 floor 에 직접 걸린다. sweep 은 정책을 한꺼번에 돌리지 않았다 — bitpipe,
  tessel_x, dynapipe_wfc 가 최대 일주일 떨어져 측정됐다. 즉 한 셀 안의 정책 간
  비교는 이미 세션 간 비교이고, floor 가 견뎌야 하는 노이즈는 세션 내 spread 가
  아니라 drift 일 수 있다.

  AAA,BBB 로 재면 A 구간과 B 구간 사이의 drift 가 정책 차이에 섞여 분리되지
  않는다. 교차하면 drift 가 양쪽에 같이 걸리므로 쌍차(pair difference)가
  drift 에 면역이고, 동시에 A 값들을 CSV 와 비교해 drift 를 따로 정량화할 수 있다.

  같은 런 수에서 세 값이 나온다:
    1. 순서 뒤집힘 여부      — 쌍차의 부호 일관성 (drift 면역)     <- 판정
    2. 세션 간 drift 크기    — 재측정 평균 vs CSV 값               <- 지금 미지
    3. 쌍차의 spread         — floor tolerance 의 직접 추정치       <- 방법론 근거

  3번이 핵심이다. floor 는 두 정책의 "차이"가 노이즈 안인지를 묻는데, 지금
  tolerance 는 단일 측정의 spread 로 대리하고 있다. 쌍차의 spread 가 그 양을
  직접 재는 것이다.

sweep_pp.run_cell 을 그대로 쓴다 — warmup 제외, median 추출, worker cleanup 이
스윕과 동일해야 CSV 값과 비교 가능하다.

Usage (Megatron-LM root, sweep_pp.py 옆):
  python3 noise.py --data-path ... --vocab-file ... --merge-file ... [--reps 3]
  python3 noise.py ... --part A          # 일반 노이즈만
  python3 noise.py ... --part B          # 경계 검증만  <-- 지금 필요한 것
  python3 noise.py ... --part B --reps 4 # 쌍차 추정을 안정화 (32런)
"""
import argparse
import csv
import statistics as st
from collections import defaultdict

import sweep_pp

# ---- tolerance 모델 (Part A 실측, noise_partA.log) ----------------------------
# 상대 ~3% 가 ~810 ms 에서 24.1 ms 로 포화. flat 24 ms 는 1000 ms 미만에서 4배
# 관대하고, 판정 가능 셀의 절반이 그 구간에 있다. 단순 상대값은 반대로 긴 셀에서
# 과대추정한다 (4154 ms 에 2.96% = 123 ms).
NOISE_REL, NOISE_CAP = 0.0296, 24.1


def tol(t):
    return min(NOISE_REL * t, NOISE_CAP)


# ---- A) 일반 노이즈: iteration 시간 스펙트럼을 커버 ----------------------------
# (model, seq, mbs, gbs, policy, vp) — 완료됨. 회귀 확인용으로 남겨둔다.
NOISE_CELLS = [
    ('small',  1024, 1, 4,  '1f1b', 0),    # ~200 ms   짧은 iteration
    ('medium', 1024, 1, 32, '1f1b', 0),    # ~2000 ms  중간
    ('large',  1024, 1, 64, '1f1b', 0),    # ~4000 ms  긴 iteration
]

# ---- B) 경계 검증: 마진/tol 로 뽑은 4셀 ---------------------------------------
# analyze_motivation.py --emit-partb 의 출력. 밴드를 절대 ms 가 아니라 마진/tol
# 비율로 잡은 이유: tol 이 길이 의존이라(2.96% -> 24 ms cap) 고정 ms 밴드는 긴
# 셀에서만 경계를 찌르고 짧은 셀은 못 찌른다.
#
# (model, seq, mbs, gbs, 기대) — 기대를 코드에 적어두면 로그가 자기설명적이 되고,
# 검사가 양쪽 답을 다 낼 수 있는지(음성·양성 대조군) 확인된다.
DECISIVE_CELLS = [
    # 마진/tol 0.22  interleaved_1f1b vs zb_h2
    ('xl',     1024, 2, 32, 'OVERLAP'),
    # 마진/tol 1.28  zb_h1 vs zb_h2  (cap 구간)
    ('medium', 1024, 2, 32, 'BOUNDARY'),
    # 마진/tol 0.72  interleaved vs looped_bfs (상대 구간)
    ('large',  1024, 1, 4,  'BOUNDARY'),
    # 마진/tol 4.03  interleaved_1f1b vs zb_h1
    ('small',  2048, 4, 32, 'SEPARATE'),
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


def one(model, seq, mbs, gbs, pol, vp, a):
    """한 번 측정. 환경 붕괴는 즉시 중단한다."""
    row = sweep_pp.run_cell(model, seq, mbs, gbs, pol, vp, a)
    print(f"      {pol:18s} {row['status']:>7} {row['median_ms']}", flush=True)
    # 가벼운 셀이 ERROR로 죽는 것은 셀 문제가 아니라 환경 붕괴(NVML 사망)의 신호다.
    # 실측: 컨테이너가 device cgroup 권한을 잃으면 모든 런이 ~10초에 초기화 실패한다.
    if row['status'] == 'ERROR' and not sweep_pp._gpu_alive():
        raise SystemExit(
            "ABORT: NVML dead. Restart the container before retrying.")
    return float(row['median_ms']) if row['status'] == 'OK' else None


def measure(model, seq, mbs, gbs, pol, vp, a, reps):
    """Part A: 같은 정책을 연속 반복."""
    return [one(model, seq, mbs, gbs, pol, vp, a) for _ in range(reps)]


def measure_paired(model, seq, mbs, gbs, p1, vp1, p2, vp2, a, reps):
    """Part B: A,B,A,B,... 교차. 반환값의 i번째 쌍은 시간상 인접하다.

    인접성이 전부다 — drift 면역은 두 측정이 서로 가까이 있다는 사실에서 온다.
    두 정책을 몰아서 재면 이 성질이 사라진다.
    """
    r1, r2 = [], []
    for i in range(reps):
        print(f"    -- rep {i + 1}/{reps}", flush=True)
        r1.append(one(model, seq, mbs, gbs, p1, vp1, a))
        r2.append(one(model, seq, mbs, gbs, p2, vp2, a))
    return r1, r2


def spread(vals):
    v = [x for x in vals if x is not None]
    if len(v) < 2:
        return None
    m = st.mean(v)
    return dict(mean=m, lo=min(v), hi=max(v), n=len(v),
                spread_ms=max(v) - min(v),
                spread=(max(v) - min(v)) / m * 100,
                dev=max(abs(x - m) for x in v) / m * 100)


def part_a(a):
    print("=" * 78)
    print(f"PART A — median_ms 재현성 ({a.reps}회 반복)")
    print("=" * 78)
    results = []
    for (model, seq, mbs, gbs, pol, vp) in NOISE_CELLS:
        tag = f"{model}/{seq} gbs{gbs} mbs{mbs} {pol}"
        print(f"\n  {tag}")
        s = spread(measure(model, seq, mbs, gbs, pol, vp, a, a.reps))
        if s:
            print(f"    -> mean={s['mean']:.1f} range=[{s['lo']:.1f},{s['hi']:.1f}] "
                  f"spread={s['spread_ms']:.1f} ms ({s['spread']:.2f}%) ±{s['dev']:.2f}%")
            results.append((tag, s))
        else:
            print("    -> 측정 실패 (OOM/ERROR)")

    print("\n  " + "-" * 74)
    print(f"  {'cell':<40}{'mean(ms)':>10}{'spread(ms)':>12}{'spread%':>9}")
    for tag, s in results:
        print(
            f"  {tag:<40}{s['mean']:>10.1f}{s['spread_ms']:>12.1f}{s['spread']:>8.2f}%")
    if results:
        print(
            f"\n  현재 모델: tol(t) = min({NOISE_REL * 100:.2f}%*t, {NOISE_CAP:g} ms)")
        for tag, s in results:
            pred = tol(s['mean'])
            flag = 'ok' if abs(pred - s['spread_ms']
                               ) <= 0.35 * pred else 'MISMATCH'
            print(
                f"    {tag:<40} 실측 {s['spread_ms']:6.1f} / 예측 {pred:6.1f}  {flag}")


def part_b(a):
    print("\n" + "=" * 78)
    print(f"PART B — tolerance 가 순서를 판별하는가 (교차 반복 {a.reps}쌍)")
    print("=" * 78)
    top2 = load_top2(a.csv)
    verdicts = []
    for (model, seq, mbs, gbs, expect) in DECISIVE_CELLS:
        key = (model, seq, mbs, gbs)
        pair = top2.get(key)
        if not pair or len(pair) < 2:
            print(f"\n  {key}: CSV에 상위 2개가 없음 — 건너뜀")
            continue
        (v1, p1, vp1), (v2, p2, vp2) = pair
        margin, T = v2 - v1, tol(v1)
        print(f"\n  {model}/{seq} gbs{gbs} mbs{mbs}   기대: {expect}")
        print(
            f"    CSV: 1위 {p1}(vp{vp1}) {v1:.1f} / 2위 {p2}(vp{vp2}) {v2:.1f}")
        print(f"         마진 {margin:.1f} ms ({margin / v1 * 100:.2f}%)  "
              f"tol {T:.1f} ms  마진/tol {margin / T:.2f}")

        r1, r2 = measure_paired(model, seq, mbs, gbs,
                                p1, vp1, p2, vp2, a, a.reps)
        s1, s2 = spread(r1), spread(r2)
        pairs = [(y - x)
                 for x, y in zip(r1, r2) if x is not None and y is not None]
        if not (s1 and s2 and len(pairs) >= 2):
            print("    -> 측정 실패")
            continue

        # 1. 판정 — 쌍차의 부호가 일관되면 순서 확정. drift 에 면역이다.
        stable = all(d > 0 for d in pairs) or all(d < 0 for d in pairs)
        winner = p1 if st.mean(pairs) > 0 else p2
        # 2. 세션 간 drift — 재측정 평균이 CSV 에서 얼마나 떨어졌나
        d1 = (s1['mean'] - v1) / v1 * 100
        d2 = (s2['mean'] - v2) / v2 * 100
        # 3. 쌍차 spread — floor tolerance 의 직접 추정치
        ps = max(pairs) - min(pairs)

        print(f"    -> {p1}: {s1['mean']:.1f} [{s1['lo']:.1f},{s1['hi']:.1f}]"
              f"   {p2}: {s2['mean']:.1f} [{s2['lo']:.1f},{s2['hi']:.1f}]")
        print(f"    -> 쌍차 (2위-1위): {[f'{d:+.1f}' for d in pairs]}"
              f"  mean {st.mean(pairs):+.1f} ms  spread {ps:.1f} ms")
        print(f"    [1] 순서: {'확정 (부호 일관)' if stable else '흔들림 (부호 뒤바뀜)'}"
              f"   승자 {winner}{'  <-- CSV와 다름!' if winner != p1 else ''}")
        print(f"    [2] 세션 간 drift: {p1} {d1:+.2f}%  {p2} {d2:+.2f}%"
              f"   (세션 내 spread {s1['spread']:.2f}% / {s2['spread']:.2f}%)")
        print(f"    [3] 쌍차 spread {ps:.1f} ms  vs  모델 tol {T:.1f} ms"
              f"   -> 모델이 {'충분' if ps <= T else '과소'}")
        # 기대와의 대조. OVERLAP 셀에서 순서가 확정되면 tol 이 과대,
        # SEPARATE 셀에서 흔들리면 tol 이 과소라는 뜻이다.
        ok = {'OVERLAP': not stable, 'SEPARATE': stable}.get(expect)
        if ok is None:
            note = '경계 셀 — 어느 쪽이든 정보'
        else:
            note = '기대와 일치' if ok else '기대와 불일치 -> tol 재조정 필요'
        print(f"    [4] {note}")
        verdicts.append((key, expect, stable, ps, T, d1, d2))

    if not verdicts:
        return
    print("\n  " + "-" * 74)
    print(f"  {'cell':<28}{'기대':>10}{'순서':>8}{'쌍차spread':>11}{'tol':>7}{'drift1':>8}")
    for key, expect, stable, ps, T, d1, _d2 in verdicts:
        tag = f"{key[0]}/{key[1]} gbs{key[3]} mbs{key[2]}"
        print(f"  {tag:<28}{expect:>10}{'확정' if stable else '흔들림':>8}"
              f"{ps:>10.1f}{T:>7.1f}{d1:>7.2f}%")
    worst_ps = max(v[3] for v in verdicts)
    worst_drift = max(abs(v[5]) for v in verdicts)
    print(f"\n  => 쌍차 spread 최대 {worst_ps:.1f} ms")
    print(f"     세션 간 drift 최대 {worst_drift:.2f}%")
    print("     drift 가 세션 내 spread 를 크게 넘으면 floor 의 tolerance 를 drift 로")
    print("     잡아야 한다. analyze_motivation.py --noise rel:0.0XX 로 재계산할 것.")
    bad = [v for v in verdicts
           if {'OVERLAP': not v[2], 'SEPARATE': v[2]}.get(v[1]) is False]
    print(f"     대조군 불일치 {len(bad)}건" +
          (f" {[v[0] for v in bad]}" if bad else ""))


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

    if a.part in ('A', 'both'):
        part_a(a)
    if a.part in ('B', 'both'):
        part_b(a)
    print("\n" + "=" * 78)


if __name__ == '__main__':
    main()
