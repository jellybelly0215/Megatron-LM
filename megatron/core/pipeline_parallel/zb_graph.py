# Copyright (c) 2025. ZB-H1/H2 schedule generation.
# fork(sail-sg/zero-bubble-pipeline-parallelism)의 Graph.manual_order + GraphConfig를
# 의존성(torch/pulp/megatron) 없이 추출한 버전. 로직은 원본 그대로 (검증됨).
#
# manual_order는 런타임 텐서와 무관한 순수 스케줄 탐색이므로 torch 불필요.

import functools
from dataclasses import dataclass
from typing import List, Optional, Set


@dataclass
class GraphConfig:
    mem_f: List[float] = None
    mem_b: List[float] = None
    mem_w: List[float] = None
    max_mem: Optional[List[float]] = None
    cost_f: List[float] = None
    cost_b: List[float] = None
    cost_w: List[float] = None
    cost_comm: float = 0.0
    print_scaling: int = 1
    max_chunks: int = 1
    n_stages: int = None
    n_micro: int = None

    def num_layer_groups(self):
        return self.n_stages * self.max_chunks

    @classmethod
    def basic_config(self, f, b, w, n_stages, n_micro, max_chunks):
        return GraphConfig(
            mem_f=[],
            mem_b=[],
            mem_w=[],
            cost_f=[f] * n_stages,
            cost_b=[b] * n_stages,
            cost_w=[w] * n_stages,
            max_chunks=max_chunks,
            n_stages=n_stages,
            n_micro=n_micro,
        )

    def __post_init__(self):
        assert all([isinstance(cost_f, float) for cost_f in self.cost_f])
        assert all([isinstance(cost_b, float) for cost_b in self.cost_b])
        assert all([isinstance(cost_w, float) for cost_w in self.cost_w])
        assert isinstance(self.cost_comm, float)
        assert all([f + b + w == 0 for (f, b, w)
                   in zip(self.mem_f, self.mem_b, self.mem_w)])
        assert self.n_stages is not None
        assert self.n_micro is not None


@dataclass
class Graph:
    nstages: int
    nmb: int
    nnodes: int
    config: GraphConfig
    parents: List[Set[int]] = None
    name: List[str] = None
    precede = None

    # ID mapping:
    # F[stage][minibatch]: 0..STAGE* MB
    # B[stage][minibatch]: STAGE* MB .. 2 * STAGE * MB
    # W[stage][minibatch]: 2 * STAGE* MB .. 3 * STAGE * MB

    def get_id(self, type, stage, mb):
        return type * (self.nstages * self.nmb) + stage * self.nmb + mb

    def get_stage(self, id):
        return (id // self.nmb) % self.nstages

    def get_cost(self, id):
        type = id // (self.nstages * self.nmb)
        stage = self.get_stage(id)
        return [self.config.cost_f[stage], self.config.cost_b[stage], self.config.cost_w[stage]][type]

    def get_mem(self, id):
        type = id // (self.nstages * self.nmb)
        stage = self.get_stage(id)
        return [self.config.mem_f[stage], self.config.mem_b[stage], self.config.mem_w[stage]][type]

    def requires_order(self, i, j):
        return (
            i != j
            and not self.precede[i][j]
            and not self.precede[j][i]
            and self.get_stage(i) == self.get_stage(j)
        )

    @classmethod
    def build_graph(cls, nstages, nmb, config):
        nnodes = nstages * nmb * 3
        g = Graph(nstages=nstages, nmb=nmb, nnodes=nnodes, config=config)
        parents = []
        name = []
        for type in range(3):
            for stage in range(nstages):
                for mb in range(nmb):
                    p = set()
                    if type == 0:
                        name.append(f'F{mb}')
                        if stage > 0:
                            p.add(g.get_id(type, stage - 1, mb))
                        if mb > 0:
                            p.add(g.get_id(type, stage, mb - 1))
                    elif type == 1:
                        name.append(f'B{mb}')
                        if stage == nstages - 1:
                            p.add(g.get_id(0, stage, mb))
                        else:
                            p.add(g.get_id(type, stage + 1, mb))
                        if mb > 0:
                            p.add(g.get_id(type, stage, mb - 1))
                    elif type == 2:
                        name.append(f'W{mb}')
                        p.add(g.get_id(1, stage, mb))
                        if mb > 0:
                            p.add(g.get_id(type, stage, mb - 1))
                    else:
                        assert False
                    parents.append(p)

        g.name = name
        g.parents = parents
        return g

    # Manual ordering producing this kind of schedule:
    # fffffffbfbfbfbfbfbwbwbwbwbwbwbwwwwww
    #  fffffbfbfbfbfbfbfbfbwbwbwbwbwwwwwwww
    #   fffbfbfbfbfbfbfbfbfbfbwbwbwwwwwwwwww
    #    fbfbfbfbfbfbfbfbfbfbfbfbwwwwwwwwwwww
    # Returns the order index of each node on its own stage
    def manual_order(
        self, allow_bubble_before_first_b=False, prioritize_b=False, no_bubble_greedy=True
    ):
        order = [0] * self.nnodes
        f = [0] * self.nstages
        b = [0] * self.nstages
        w = [0] * self.nstages
        o = [0] * self.nstages
        m = [0] * self.nstages
        e = [0] * self.nstages
        t = [0] * self.nnodes
        max_mem = self.config.max_mem or [
            self.get_mem(self.get_id(0, stage, 0)) * self.nmb * 3 for stage in range(self.nstages)]
        comm = self.config.cost_comm
        order_str = [""] * self.nstages
        stage_bubble = [0] * self.nstages

        def get_max_bubble():
            max_bubble = 0
            for bb in stage_bubble:
                max_bubble = max(max_bubble, bb)
            return max_bubble

        def put(stage_j, type_k):
            if type_k == 0:
                _i = f[stage_j]
            elif type_k == 1:
                _i = b[stage_j]
            else:
                _i = w[stage_j]
            _j = stage_j
            _id = self.get_id(type_k, _j, _i)
            _mem = self.get_mem(_id)
            _cost = self.get_cost(_id)
            # TODO
            # assert m[_j] + _mem <= max_mem[stage_j]

            tmp = e[_j] + _cost
            no_bubble = tmp
            if _j > 0 and type_k == 0:
                tmp = max(tmp, t[self.get_id(0, _j - 1, _i)] + comm + _cost)
            if _j < self.nstages - 1 and type_k == 1:
                tmp = max(tmp, t[self.get_id(1, _j + 1, _i)] + comm + _cost)
            if f[_j] > 0:
                stage_bubble[_j] += tmp - no_bubble
            e[_j] = tmp
            t[_id] = tmp
            m[_j] += _mem
            order[_id] = o[_j]
            if type_k == 0:
                f[_j] += 1
            elif type_k == 1:
                b[_j] += 1
            else:
                w[_j] += 1
            o[_j] += 1
            fbw = "fbw"
            order_str[stage_j] += fbw[type_k]

        for i in range(self.nmb):
            if i == 0:
                for j in range(self.nstages):
                    put(j, 0)
                f_required = [0] * self.nstages
                last_t = 0
                for j in range(self.nstages - 1, -1, -1):
                    if j == self.nstages - 1:
                        last_t = t[self.get_id(0, j, i)] + \
                            self.get_cost(self.get_id(1, j, i))
                        continue
                    mem = m[j]
                    cost = e[j]
                    while True:
                        f_id = self.get_id(0, j, f[j] + f_required[j])
                        if f[j] + f_required[j] < self.nmb and mem + self.get_mem(f_id) <= max_mem[j]:
                            if allow_bubble_before_first_b:
                                if cost + self.get_cost(f_id) > last_t + comm:
                                    break
                            else:
                                if cost >= last_t + comm:
                                    break
                            mem += self.get_mem(f_id)
                            cost += self.get_cost(f_id)
                            f_required[j] += 1
                        else:
                            break
                    last_t = max(cost, last_t + comm) + \
                        self.get_cost(self.get_id(1, j, i))
                for j in range(self.nstages):
                    while j > 0 and f_required[j] > 0 and f_required[j] >= f_required[j - 1] and f[j] + f_required[
                            j] < self.nmb:
                        f_required[j] -= 1
                for j in range(self.nstages):
                    for _ in range(f_required[j]):
                        put(j, 0)
                for j in range(self.nstages - 1, -1, -1):
                    put(j, 1)
                continue
            f_required = [0] * self.nstages
            for j in range(self.nstages):
                if f[j] >= self.nmb:
                    continue
                if j + 1 < self.nstages and f[j] >= f[j + 1] + 2 and prioritize_b:
                    next_plus_fw = (
                        e[j + 1]
                        + self.get_cost(self.get_id(0, j + 1, f[j + 1]))
                        + self.get_cost(self.get_id(1, j + 1, b[j + 1]))
                        + comm
                    )
                    if e[j] >= next_plus_fw:
                        continue
                    f_id = self.get_id(0, j, f[j])
                    f_mem = self.get_mem(f_id)
                    w_cost, w_cnt = 0, 0
                    mem_with_w = m[j] + f_mem
                    while mem_with_w > max_mem[j] and w[j] + w_cnt < b[j]:
                        w_id = self.get_id(2, j, w[j] + w_cnt)
                        w_cost += self.get_cost(w_id)
                        mem_with_w += self.get_mem(w_id)
                        w_cnt += 1
                    if e[j] + self.get_cost(f_id) + w_cost <= next_plus_fw:
                        f_required[j] = 1
                        continue

                    w_cost, w_cnt = 0, 0
                    # mem_with_w = m[j]
                    # while w[j] + w_cnt < b[j]:
                    #     w_id = self.get_id(2, j, w[j] + w_cnt)
                    #     w_cost += self.get_cost(w_id)
                    #     mem_with_w += self.get_mem(w_id)
                    #     w_cnt += 1
                    # if e[j] + w_cost >= next_plus_fw:
                    #     continue
                    if next_plus_fw - (e[j] + w_cost) <= get_max_bubble() - stage_bubble[j]:
                        # TODO: can sample here
                        continue
                f_required[j] = 1
            for j in range(self.nstages - 2, -1, -1):
                f_required[j] = min(f_required[j], f_required[j + 1])
            for j in range(self.nstages):
                if f_required[j] == 0:
                    continue
                f_id = self.get_id(0, j, f[j])
                mem = self.get_mem(f_id)
                while m[j] + mem > max_mem[j]:
                    if w[j] >= b[j]:
                        raise ValueError("Cannot fit memory")
                    put(j, 2)
                if j > 0:
                    while (
                        w[j] < b[j]
                        and e[j] + self.get_cost(self.get_id(2, j, w[j]))
                        <= t[self.get_id(0, j - 1, f[j])] + comm
                    ):
                        put(j, 2)
                    if w[j] < b[j] and e[j] < t[self.get_id(0, j - 1, f[j])] + comm:
                        # TODO: e[j] + self.get_cost(self.get_id(2, j, w[j])) > t[self.get_id(0, j - 1, f[j])] + comm
                        if (
                            t[self.get_id(0, j - 1, f[j])] + comm - e[j]
                            <= get_max_bubble() - stage_bubble[j]
                        ):
                            # TODO: can sample here
                            if no_bubble_greedy:
                                put(j, 2)
                        else:
                            put(j, 2)
                put(j, 0)
            for j in range(self.nstages - 1, -1, -1):
                assert b[j] == i
                b_id = self.get_id(1, j, b[j])
                mem = self.get_mem(b_id)
                while m[j] + mem > max_mem[j]:
                    if w[j] >= b[j]:
                        raise ValueError("Cannot fit memory")
                    put(j, 2)
                if j + 1 < self.nstages:
                    while (
                        w[j] < b[j]
                        and e[j] + self.get_cost(self.get_id(2, j, w[j]))
                        <= t[self.get_id(1, j + 1, i)] + comm
                    ):
                        put(j, 2)
                    if w[j] < b[j] and e[j] < t[self.get_id(1, j + 1, i)] + comm:
                        # TODO: e[j] + self.get_cost(self.get_id(2, j, w[j])) > t[self.get_id(1, j + 1, i)] + comm
                        if (
                            t[self.get_id(1, j + 1, i)] + comm - e[j]
                            <= get_max_bubble() - stage_bubble[j]
                        ):
                            # TODO: can sample here
                            if no_bubble_greedy:
                                put(j, 2)
                        else:
                            put(j, 2)
                if j == 0 and f[j] == self.nmb:
                    while w[j] < b[j]:
                        put(j, 2)
                put(j, 1)

        for i in range(self.nstages):
            while w[i] < self.nmb:
                put(i, 2)
            # print(f"{' ' * i}{order_str[i]}  -> {e[i]}")

        for i in range(self.nstages):
            for j in range(self.nmb):
                f_id = self.get_id(0, i, j)
                b_id = self.get_id(1, i, j)
                w_id = self.get_id(2, i, j)
                f_cost = self.get_cost(f_id)
                b_cost = self.get_cost(b_id)
                w_cost = self.get_cost(w_id)
                assert t[b_id] >= t[f_id] + b_cost
                assert t[w_id] >= t[b_id] + \
                    w_cost, f"{i}-{j}, {t[w_id]} >= {t[b_id]} + {w_cost}"
                if i > 0:
                    assert t[f_id] >= t[self.get_id(
                        0, i - 1, j)] + comm + f_cost, f"{i}-{j}"
                if i < self.nstages - 1:
                    assert t[b_id] >= t[self.get_id(
                        1, i + 1, j)] + comm + b_cost

        # print(order)
        best_time = 0
        for i in range(self.nstages):
            time_i = (
                t[self.get_id(2, i, self.nmb - 1)]
                - t[self.get_id(0, i, 0)]
                + self.get_cost(self.get_id(0, i, 0))
            )
            best_time = max(best_time, time_i)

        return order, t, best_time


# ============================================================================
# ZB-H1/H2 스케줄 빌더 (우리 executor가 호출하는 진입점)
# ============================================================================
def _build_dynapipe_wfc(p, m):
    """DynaPipe `wait-free-cyclic` compute 스케줄.

    DynaPipe의 execution planner는 schedule_method="dynamic"(기본값)에서
    valid_schedule_methods를 열거하는데, linear device assignment에서 그 목록은
        ["wait-free-cyclic"] + ["1F1B"]  (dynapipe/pipe/utils.py)
    이다. 즉 PP>1 uniform 분할에서 planner가 고르는 스케줄은 정확히 두 개이고,
    1F1B는 이미 정책 집합에 있으나 wait-free-cyclic은 없다.

    상류 구현(dynapipe.schedule_opt.get_scheduler_class("wait-free-cyclic"))을
    uniform micro-batch spec으로 돌려 얻은 순서와 byte-identical 검증됨
    (PP ∈ {2,4,8} × M ∈ {4,8,16,32,64}):

        warmup(rank) = min(2*(p - rank) - 1, m) 개의 F,
        이후 [B, F] 교대, F 소진 후 잔여 B.

    warmup 깊이 2p-1은 ZB-H2의 activation 예산과 같으나 W 분할이 없다. 즉
    (예산, 분할) 행렬에서 (2p-1, 분할 없음) 칸을 채운다.

    W는 각 B 직후에 즉시 방출한다. DynaPipe는 B를 분할하지 않으며, 사이에
    아무것도 없는 B→W는 full backward와 수학적으로 동일하다. executor를
    수정하지 않고 WeightGradStore.assert_empty()를 만족시키기 위한 표현이다.
    peak in-flight forward activation은 min(2p-1, m)으로 유지된다(W는
    activation을 추가로 잡지 않는다).
    """
    nodes = []
    for rank in range(p):
        warmup = min(2 * (p - rank) - 1, m)
        seq, nf, nb = [], 0, 0
        for _ in range(warmup):
            seq.append(('F', nf))
            nf += 1
        while nb < m:
            seq.append(('B', nb))
            seq.append(('W', nb))
            nb += 1
            if nf < m:
                seq.append(('F', nf))
                nf += 1
        assert nf == m and nb == m, (rank, nf, nb, m)
        nodes.append(seq)
    return nodes


def _build_1f1b_bw(p, m):
    """통제 정책: 1F1B 순서 + B,W 인접.

    스케줄(warmup 깊이 p-1-rank, 쌍 순서 F,B)은 stock 1f1b와 완전히 동일하고,
    backward 경로만 ZB 계열과 같아진다 -- B가 dgrad만 계산해 grad를 먼저 보내고
    wgrad를 직후 W에서 처리한다.

    존재 이유: zb_h1/zb_h2/zb_v/dynapipe_wfc 의 1f1b 대비 이득에는 두 성분이
    섞여 있다. (1) 노드 재배치로 bubble을 메우는 효과, (2) B 분할로 grad send가
    앞당겨져 wgrad가 통신과 겹치는 효과. (2)는 스케줄이 아니라 executor 경로의
    성질이므로, 스케줄을 고정한 채 (2)만 켠 이 정책과 stock 1f1b 를 비교하면
    두 성분을 분리할 수 있다. TCP + NCCL_P2P_DISABLE 로 통신 지배적인 환경에서는
    (2)가 클 수 있다.

    peak activation 은 stock 1f1b 와 동일한 p (W 는 activation 을 추가로 잡지
    않고, B 직후에 즉시 소비된다).

    논문 표에 싣는 정책이 아니라 ablation 용이다.
    """
    nodes = []
    for rank in range(p):
        warmup = min(p - 1 - rank, m)
        seq, nf, nb = [], 0, 0
        for _ in range(warmup):
            seq.append(('F', nf))
            nf += 1
        while nb < m:
            if nf < m:
                seq.append(('F', nf))
                nf += 1
            seq.append(('B', nb))
            seq.append(('W', nb))
            nb += 1
        assert nf == m and nb == m, (rank, nf, nb, m)
        nodes.append(seq)
    return nodes


@functools.lru_cache(maxsize=None)
def build_zb_schedule(policy, p, m):
    """ZB-H1/H2 compute 스케줄 생성.

    Args:
        policy: 'zb_h1' (peak=pMB) or 'zb_h2' (peak≈(2p-1)MB)
        p: pipeline parallel size (n_stages)
        m: number of microbatches

    Returns:
        nodes: list of length p. nodes[rank] = [(type, mb), ...]
               type ∈ {'F','B','W'}, mb = microbatch index (0-based).
               통신 정보는 없음 — executor가 type/stage로부터 자체 도출.

    검증됨 (fork 원본과 bit-identical 패턴):
        zb_h1 PP=4 M=8 stage0: FFFFBWFBWFBWFBWFBWBWBWBW
        zb_h2 PP=4 M=8 stage0: FFFFFFFBFWBWBWBWBWBWBWBW
        모든 stage에서 B소비순==F생성순, W소비순==B생성순 (완전 FIFO).
    """
    if policy == 'dynapipe_wfc':
        return _build_dynapipe_wfc(p, m)
    if policy == '1f1b_bw':
        return _build_1f1b_bw(p, m)
    assert policy in ('zb_h1', 'zb_h2'), f"unsupported policy: {policy}"
    max_mem_unit = p if policy == 'zb_h1' else 2 * p

    cfg = GraphConfig(
        mem_f=[1.0] * p, mem_b=[0.0] * p, mem_w=[-1.0] * p,   # ΔM 규약, 합 0
        max_mem=[float(max_mem_unit)] * p,
        cost_f=[1.0] * p, cost_b=[1.0] * p, cost_w=[1.0] * p, cost_comm=0.0,
        n_stages=p, n_micro=m, max_chunks=1,
    )
    g = Graph.build_graph(p, m, cfg)
    result = g.manual_order()
    # manual_order는 (order, t, best_time) 반환. order_str은 내부 변수라
    # order 배열로부터 stage별 (type, mb) 시퀀스를 복원한다.
    order = result[0]
    nodes = []
    for s in range(p):
        # 이 stage의 모든 노드를 order(순번)으로 정렬
        stage_nodes = []
        for typ in range(3):           # 0=F,1=B,2=W
            for mb in range(m):
                nid = typ * (p * m) + s * m + mb
                stage_nodes.append((order[nid], "FBW"[typ], mb))
        stage_nodes.sort(key=lambda x: x[0])
        nodes.append([(t, mb) for (_, t, mb) in stage_nodes])
    return nodes


if __name__ == '__main__':
    for pol in ('zb_h1', 'zb_h2'):
        nodes = build_zb_schedule(pol, 4, 8)
        print(f"\n{pol} PP=4 M=8:")
        for s, seq in enumerate(nodes):
            assert len(seq) == 24, f"stage{s}: {len(seq)} nodes"
            print(f"  stage{s}: {''.join(t for (t,_) in seq)}")
