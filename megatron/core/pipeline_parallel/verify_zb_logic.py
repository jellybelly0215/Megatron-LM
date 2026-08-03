#!/usr/bin/env python3
# ZB-H1/H2 로직 단위 검증 (GPU/torch 불필요, 컨테이너 밖에서도 실행 가능).
# 검증 대상:
#   1) build_zb_schedule 스케줄이 fork 원본과 동일 패턴 + 노드 수(3M) 정확
#   2) executor 제어흐름 dry-run: 데드락/FIFO/wgrad-큐 정합성
#
# 사용:
#   python verify_zb_logic.py                    # zb_graph.py가 PYTHONPATH에 있을 때
#   PYTHONPATH=/path/to/zb_graph_dir python verify_zb_logic.py

import sys
import importlib.util


def load_zb_graph():
    """zb_graph.py를 여러 경로에서 시도해 로드."""
    candidates = [
        'megatron.core.pipeline_parallel.zb_graph',   # 설치된 트리
    ]
    for mod in candidates:
        try:
            m = importlib.import_module(mod)
            return m.build_zb_schedule
        except Exception:
            pass
    # 파일 직접 로드 폴백
    for path in ('./zb_graph.py', '/mnt/user-data/outputs/zb_graph.py'):
        try:
            spec = importlib.util.spec_from_file_location('zb_graph', path)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return m.build_zb_schedule
        except Exception:
            pass
    raise RuntimeError("zb_graph.py를 찾을 수 없음. PYTHONPATH 또는 현재 디렉토리 확인.")


build_zb_schedule = load_zb_graph()


# fork 원본 기대값 (probe로 확인된 것)
EXPECTED = {
    ('zb_h1', 4, 8): [
        "FFFFBWFBWFBWFBWFBWBWBWBW",
        "FFFBFBWFBWFBWFBWFBWBWBWW",
        "FFBFBFBWFBWFBWFBWFBWBWWW",
        "FBFBFBFBWFBWFBWFBWFBWWWW",
    ],
    ('zb_h2', 4, 8): [
        "FFFFFFFBFWBWBWBWBWBWBWBW",
        "FFFFFBFBFBFBWBWBWBWBWWWW",
        "FFFBFBFBFBFBFBWBWBWWWWWW",
        "FBFBFBFBFBFBFBFBWWWWWWWW",
    ],
}


def test_schedule_patterns():
    print("=== TEST 1: 스케줄 패턴 (fork 원본 대조) ===")
    ok = True
    for (pol, p, m), expected in EXPECTED.items():
        nodes = build_zb_schedule(pol, p, m)
        for s in range(p):
            got = "".join(t for (t, _) in nodes[s])
            if got != expected[s]:
                print(f"  FAIL {pol} PP={p} M={m} stage{s}:")
                print(f"       expected {expected[s]}")
                print(f"       got      {got}")
                ok = False
            if len(nodes[s]) != 3 * m:
                print(f"  FAIL {pol} stage{s}: node count {len(nodes[s])} != {3*m}")
                ok = False
    print("  OK" if ok else "  FAILED")
    return ok


def test_node_counts():
    print("=== TEST 2: 노드 수 (F=B=W=M, 전 stage) ===")
    ok = True
    for pol in ('zb_h1', 'zb_h2'):
        for (p, m) in [(4, 4), (4, 8), (4, 12), (8, 16), (2, 4)]:
            nodes = build_zb_schedule(pol, p, m)
            for s in range(p):
                cnt = {'F': 0, 'B': 0, 'W': 0}
                for (t, _) in nodes[s]:
                    cnt[t] += 1
                if not (cnt['F'] == cnt['B'] == cnt['W'] == m):
                    print(f"  FAIL {pol} PP={p} M={m} stage{s}: {cnt}")
                    ok = False
    print("  OK" if ok else "  FAILED")
    return ok


def dryrun_executor(policy, p, m):
    """executor 메인 루프를 통신/버퍼 관점에서 dry-run.
    반환: (finished, errors)"""
    nodes = build_zb_schedule(policy, p, m)
    fwd_ch = [[] for _ in range(p + 1)]   # into stage s (from s-1)
    bwd_ch = [[] for _ in range(p + 1)]   # into stage s (from s+1)
    ptr = [0] * p
    buf = [[] for _ in range(p)]          # F append, B pop(0)
    wq = [0] * p                          # B +1(flush), W -1(pop)
    errors = []
    progressed = True
    while progressed:
        progressed = False
        for s in range(p):
            if ptr[s] >= len(nodes[s]):
                continue
            typ, mb = nodes[s][ptr[s]]
            if typ == 'F':
                if s > 0:
                    if not fwd_ch[s] or fwd_ch[s][0] != mb:
                        continue
                    fwd_ch[s].pop(0)
                buf[s].append(mb)
                if s < p - 1:
                    fwd_ch[s + 1].append(mb)
            elif typ == 'B':
                if s < p - 1:
                    if not bwd_ch[s] or bwd_ch[s][0] != mb:
                        continue
                    bwd_ch[s].pop(0)
                if not buf[s]:
                    errors.append(f"stage{s} B{mb}: buffer underflow")
                    ptr[s] += 1
                    progressed = True
                    continue
                popped = buf[s].pop(0)
                if popped != mb:
                    errors.append(f"stage{s} B{mb}: FIFO mismatch popped={popped}")
                wq[s] += 1
                if s > 0:
                    bwd_ch[s - 1].append(mb)
            elif typ == 'W':
                if wq[s] <= 0:
                    errors.append(f"stage{s} W{mb}: wgrad queue empty")
                else:
                    wq[s] -= 1
            ptr[s] += 1
            progressed = True
    finished = all(ptr[s] == len(nodes[s]) for s in range(p))
    for s in range(p):
        if buf[s]:
            errors.append(f"stage{s}: buffer leftover {buf[s]}")
        if wq[s] != 0:
            errors.append(f"stage{s}: wgrad queue depth {wq[s]}")
    for s in range(p + 1):
        if fwd_ch[s]:
            errors.append(f"fwd_ch[{s}] leftover {fwd_ch[s]}")
        if bwd_ch[s]:
            errors.append(f"bwd_ch[{s}] leftover {bwd_ch[s]}")
    return finished, errors


def test_executor_dryrun():
    print("=== TEST 3: executor 제어흐름 (데드락/FIFO/wgrad) ===")
    ok = True
    for pol in ('zb_h1', 'zb_h2'):
        for (p, m) in [(4, 4), (4, 8), (4, 12), (8, 16)]:
            fin, errs = dryrun_executor(pol, p, m)
            status = "OK" if (fin and not errs) else "FAIL"
            print(f"  [{status}] {pol} PP={p} M={m} finished={fin}")
            for e in errs:
                print(f"       ! {e}")
            if not (fin and not errs):
                ok = False
    print("  OK" if ok else "  FAILED")
    return ok


if __name__ == '__main__':
    results = [
        test_schedule_patterns(),
        test_node_counts(),
        test_executor_dryrun(),
    ]
    print()
    if all(results):
        print("ALL LOGIC TESTS PASSED")
        sys.exit(0)
    else:
        print("SOME TESTS FAILED")
        sys.exit(1)