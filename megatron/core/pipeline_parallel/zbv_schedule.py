# Copyright (c) 2025. ZB-V schedule generation (standalone port from sail-sg fork).
# graph.py + zbv.py + passes.py + communication.py 를 의존성(torch/megatron/pulp) 없이 병합.
# 로직은 fork 원본 그대로. post_validation/offload 경로는 사용 안 함.

import os as _os
import dataclasses
import functools
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Set, Tuple


# ===== graph.py =====


class FuncType(Enum):
    F = "F"
    B = "B"
    W = "W"
    R = "R"
    BW = "BW"
    SEND_FORWARD = "SEND_FORWARD"
    RECV_FORWARD = "RECV_FORWARD"
    SEND_BACKWARD = "SEND_BACKWARD"
    RECV_BACKWARD = "RECV_BACKWARD"
    POST_VALIDATION = "POST_VALIDATION"
    SEND_POST_VALIDATION = "SEND_POST_VALIDATION"
    RECV_POST_VALIDATION = "RECV_POST_VALIDATION"
    OFFLOAD_BARRIER = "OFFLOAD_BARRIER"
    OFFLOAD_SEND_START = "OFFLOAD_SEND_START"
    OFFLOAD_SEND_END = "OFFLOAD_SEND_END"
    OFFLOAD_RECV_PREP = "OFFLOAD_RECV_PREP"
    OFFLOAD_RECV_START = "OFFLOAD_RECV_START"
    OFFLOAD_RECV_END = "OFFLOAD_RECV_END"

    def __str__(self):
        return self.value

    def __repr__(self):
        return self.value

    def is_offload(self):
        return self in {FuncType.OFFLOAD_BARRIER, FuncType.OFFLOAD_SEND_START, FuncType.OFFLOAD_SEND_END,
                        FuncType.OFFLOAD_RECV_PREP, FuncType.OFFLOAD_RECV_START, FuncType.OFFLOAD_RECV_END}

    def has_offload_barrier(self):
        return self in {
            FuncType.OFFLOAD_BARRIER,
            FuncType.OFFLOAD_SEND_START,
            FuncType.OFFLOAD_RECV_START,
        }

    def is_computation(self):
        return self in {F, B, W, BW, R}

    def is_communication(self):
        return self in {
            FuncType.SEND_FORWARD,
            FuncType.RECV_FORWARD,
            FuncType.SEND_BACKWARD,
            FuncType.RECV_BACKWARD,
            FuncType.POST_VALIDATION,
            FuncType.SEND_POST_VALIDATION,
            FuncType.RECV_POST_VALIDATION,
        }

    def is_send(self):
        return self in {
            FuncType.SEND_FORWARD,
            FuncType.SEND_BACKWARD,
            FuncType.SEND_POST_VALIDATION,
        }

    def is_recv(self):
        return self in {
            FuncType.RECV_FORWARD,
            FuncType.RECV_BACKWARD,
            FuncType.RECV_POST_VALIDATION,
        }

    def peer_type(self):
        pairs = [
            (FuncType.SEND_FORWARD, FuncType.RECV_FORWARD),
            (FuncType.SEND_BACKWARD, FuncType.RECV_BACKWARD),
            (FuncType.SEND_POST_VALIDATION, FuncType.RECV_POST_VALIDATION),
        ]
        m = {k: v for k, v in pairs}
        m.update({v: k for k, v in pairs})
        return m[self]

    def is_backward_comm(self):
        return self in {
            FuncType.SEND_BACKWARD,
            FuncType.RECV_BACKWARD,
        }

    def is_post_validation_related(self):
        return self in (
            FuncType.POST_VALIDATION,
            FuncType.SEND_POST_VALIDATION,
            FuncType.RECV_POST_VALIDATION,
        )


F = FuncType.F
B = FuncType.B
W = FuncType.W
BW = FuncType.BW
R = FuncType.R


class CommDirection(Enum):
    NEXT = 0
    PREV = 1


@dataclass(eq=True, frozen=True)
class NodeKey:
    type: FuncType
    layer_group_idx: int
    microbatch: int
    seq_split_idx: int

    def __post_init__(self):
        assert isinstance(self.type, FuncType)

    def __hash__(self):
        return hash((self.type, self.layer_group_idx, self.microbatch, self.seq_split_idx))


@dataclass(eq=True)
class ScheduledNode:
    type: FuncType
    stage: int
    microbatch: int
    chunk: int = 0
    seq_split_idx: int = 0
    # None for post validation ops
    layer_group_idx: Optional[int] = None
    start_time: Optional[int] = None
    completion_time: Optional[int] = None
    # Only for computation node
    # None means peer is on the same stage.
    recv_peer_stage: Optional[int] = None
    send_peer_stage: Optional[int] = None
    # Only for communication node
    comm_direction: Optional[CommDirection] = None
    comm_peer_stage: Optional[int] = None
    comm_pair_id: Optional[int] = None
    rollback: bool = False
    need_recompute: bool = False
    should_offload: bool = False

    def __post_init__(self):
        assert isinstance(self.type, FuncType)

    def __hash__(self):
        return hash(self.get_key())

    def get_key(self):
        return NodeKey(self.type, self.layer_group_idx, self.microbatch, self.seq_split_idx)

    def get_prev_key(self, n_layer_groups: int):
        assert self.layer_group_idx is not None
        if self.type == F:
            if self.layer_group_idx == 0:
                return None
            prev_layer_group_idx = self.layer_group_idx - 1
            return NodeKey(self.type, prev_layer_group_idx, self.microbatch, self.seq_split_idx)
        if self.type in (B, BW):
            prev_layer_group_idx = self.layer_group_idx + 1
            assert prev_layer_group_idx <= n_layer_groups
            if prev_layer_group_idx == n_layer_groups:
                return NodeKey(F, self.layer_group_idx, self.microbatch, self.seq_split_idx)
            return NodeKey(self.type, prev_layer_group_idx, self.microbatch, self.seq_split_idx)
        if self.type == R:
            return NodeKey(F, self.layer_group_idx, self.microbatch, self.seq_split_idx)
        assert self.type == W
        return NodeKey(B, self.layer_group_idx, self.microbatch, self.seq_split_idx)

    def get_activation_key(self):
        return self.microbatch, self.chunk, self.seq_split_idx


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

    def get_cost(self, stage: int, func_type: FuncType):
        if func_type == BW:
            return self.cost_b[stage] + self.cost_w[stage]
        return {
            F: self.cost_f,
            B: self.cost_b,
            W: self.cost_w,
        }[func_type][stage]


# ===== zbv.py (PipelineGraph) =====


class PipelineGraph(object):
    def __init__(
        self, n_stage, n_micro, f_cost, b_cost, w_cost, c_cost,
        f_mem, b_mem, w_mem, max_mem=None,
    ):
        self.n_node = 6 * n_stage * n_micro
        self.n_stage = n_stage
        self.n_micro = n_micro
        self.f_cost = f_cost
        self.b_cost = b_cost
        self.w_cost = w_cost
        self.c_cost = c_cost
        self.f_mem = f_mem
        self.b_mem = b_mem
        self.w_mem = w_mem
        self.fbw_cost = [f_cost, b_cost, w_cost]
        self.fbw_mem = [f_mem, b_mem, w_mem]
        self.max_mem = max_mem or f_mem * self.n_stage * 2

    def get_id(self, cat, chunk, stage, micro):
        return cat * 2 * self.n_stage * self.n_micro + chunk * self.n_stage * self.n_micro + stage * self.n_micro + micro

    def try_v_schedule(self, fill_f=True, fill_b=True, approved_bubble=None):
        count = []
        for i in range(self.n_stage):
            count.append([0] * 6)

        end_time = [-1] * self.n_node
        cur_time = [0] * self.n_stage
        mem = [0] * self.n_stage
        stage_bubble = [0] * self.n_stage
        pending_w = [deque() for _ in range(self.n_stage)]
        schedule = [[] for _ in range(self.n_stage)]
        stage_str = ["    " * i for i in range(self.n_stage)]

        if approved_bubble is None:
            approved_bubble = [-1] * self.n_stage
        max_approved_bubble = max(approved_bubble)

        def get_max_stage_bubble(stage=-1):
            max_stage_bubble = 0
            for bb in stage_bubble:
                max_stage_bubble = max(max_stage_bubble, bb)
            if stage >= 0:
                max_stage_bubble = max(
                    max_stage_bubble, max_approved_bubble - approved_bubble[stage])
            return max_stage_bubble

        def put_w(stage):
            assert len(pending_w[stage]) > 0
            _, chunk_, _ = pending_w[stage].popleft()
            put(2, chunk_, stage)

        def put(cat, chunk, stage, assert_cnt=True):
            _tmp = _no_bubble = cur_time[stage] + self.fbw_cost[cat]
            _cnt = count[stage][cat * 2 + chunk]
            # assert _cnt < self.n_micro
            if _cnt >= self.n_micro:
                if not assert_cnt:
                    stage_str[stage] += "    "
                    cur_time[stage] = _tmp  # TODO
                    return
                assert False
            assert mem[stage] + self.fbw_mem[cat] <= self.max_mem
            stage_str[stage] += "FfBbWw"[cat * 2 + chunk] + \
                str(_cnt + 1) + " " * (3 - len(str(_cnt + 1)))
            if cat > 0 or chunk > 0:
                last_id = cat * 2 + chunk - 1
                if cat < 2:
                    # if end_time[self.get_id(last_id // 2, last_id % 2, stage, _cnt)] < 0:
                    #     print(cat, chunk, stage, _cnt)
                    #     self.print_details(end_time)
                    assert end_time[self.get_id(
                        last_id // 2, last_id % 2, stage, _cnt)] >= 0
                else:
                    assert end_time[self.get_id(1, chunk, stage, _cnt)] >= 0
            if chunk == 1 and cat < 2:
                if stage < self.n_stage - 1:
                    _fa_id = self.get_id(cat, chunk, stage + 1, _cnt)
                    assert end_time[_fa_id] >= 0
                    _tmp = max(_tmp, end_time[_fa_id] +
                               self.c_cost + self.fbw_cost[cat])
            if chunk == 0 and cat < 2:
                if stage > 0:
                    _fa_id = self.get_id(cat, chunk, stage - 1, _cnt)
                    # if end_time[_fa_id] < 0:
                    #     print(cat, chunk, stage, _cnt)
                    #     self.print_details(end_time)
                    assert end_time[_fa_id] >= 0, f"{cat}, {chunk}, {stage}, {_cnt}"
                    _tmp = max(_tmp, end_time[_fa_id] +
                               self.c_cost + self.fbw_cost[cat])
            _id = self.get_id(cat, chunk, stage, _cnt)
            if count[stage][0] > 0:
                stage_bubble[stage] += _tmp - _no_bubble
            end_time[_id] = _tmp
            cur_time[stage] = _tmp
            mem[stage] += self.fbw_mem[cat]
            # noinspection PyTypeChecker
            schedule[stage].append((cat, chunk, _cnt))
            if cat == 1:
                pending_w[stage].append((2, chunk, _cnt))
            count[stage][cat * 2 + chunk] += 1

        # for _ in range(2 * self.n_stage):
        #     for i in range(self.n_stage):
        #         if count[i][1] >= count[i][0]:
        #             put(0, 0, i, assert_cnt=False)
        #             continue
        #         if i == self.n_stage - 1:
        #             put(0, 1, i, assert_cnt=False)
        #             continue
        #         fa_id = self.get_id(0, 1, i + 1, count[i][1])
        #         if 0 <= end_time[fa_id] < cur_time[i + 1]:  # TODO
        #             put(0, 1, i, assert_cnt=False)
        #         else:
        #             put(0, 0, i, assert_cnt=False)

        for i in range(self.n_stage):
            put(0, 0, i)
        for i in range(self.n_stage - 1, -1, -1):
            if i == self.n_stage - 1:
                put(0, 1, i)
                continue
            tmp = end_time[self.get_id(0, 1, i + 1, 0)] + self.c_cost
            while mem[i] + self.fbw_mem[0] * (2 + i * 2) <= self.max_mem and cur_time[i] + self.fbw_cost[0] <= tmp and count[i][0] < self.n_micro:
                for j in range(i + 1):
                    put(0, 0, j)
            put(0, 1, i)
        iter_chunk_ = 0
        end_tmp = 0
        for i in range(self.n_stage):
            if i == 0:
                end_tmp = cur_time[0] + self.fbw_cost[1]
                continue
            tmp = end_tmp + self.c_cost
            while count[i][0] + count[i][1] < count[i - 1][0] + count[i - 1][1] or count[i][1] <= count[i - 1][1] < self.n_micro:
                for j in range(self.n_stage - 1, i - 1, -1):
                    if count[j][iter_chunk_] < self.n_micro:
                        put(0, iter_chunk_, j)
                iter_chunk_ = 1 - iter_chunk_
            # while mem[i] + self.fbw_mem[0] <= self.max_mem and cur_time[i] + self.fbw_cost[0] <= tmp:
            #     if iter_chunk_ == 0 and count[i][0] >= count[i - 1][0]:
            #         break
            #     for j in range(self.n_stage - 1, i - 1, -1):
            #         if count[j][iter_chunk_] < self.n_micro:
            #             put(0, iter_chunk_, j)
            #     iter_chunk_ = 1 - iter_chunk_
            # end_tmp = max(tmp, cur_time[i]) + self.fbw_cost[1]

        # init_bubble = get_max_stage_bubble()
        # print(stage_bubble)
        for _ in range(2 * self.n_micro):
            # check mem before putting b
            for i in range(self.n_stage):
                while mem[i] + self.fbw_mem[1] > self.max_mem:
                    assert len(pending_w[i]) > 0
                    put_w(i)
            b0_ranks, b1_ranks = [], []
            for i in range(self.n_stage):
                if count[i][3] >= count[i][2]:
                    b0_ranks.append(i)
                elif i == self.n_stage - 1:
                    b1_ranks.append(i)
                else:
                    fa_id = self.get_id(1, 1, i + 1, count[i][3])
                    if end_time[fa_id] >= 0 or count[i][2] >= self.n_micro:
                        b1_ranks.append(i)
                    else:
                        b0_ranks.append(i)
            b_ranks = []
            # put b1
            for i in reversed(b1_ranks):
                b_ranks.append((i, 1))
            # put b0
            for i in b0_ranks:
                b_ranks.append((i, 0))
            for i, _chunk_ in b_ranks:
                fa_id = -1
                if _chunk_ == 1 and i < self.n_stage - 1:
                    fa_id = self.get_id(1, 1, i + 1, count[i][3])
                if _chunk_ == 0 and i > 0:
                    fa_id = self.get_id(1, 0, i - 1, count[i][2])
                while len(pending_w[i]) > 0 and fa_id >= 0 and end_time[fa_id] + self.c_cost >= cur_time[i] + self.fbw_cost[2]:
                    # fill the bubble
                    put_w(i)
                if len(pending_w[i]) > 0 and end_time[fa_id] + self.c_cost - cur_time[i] > get_max_stage_bubble(i) - stage_bubble[i]:
                    if _chunk_ == 1:
                        put_w(i)
                    elif fill_b:
                        put_w(i)
                put(1, _chunk_, i)

            # put f
            for i in range(self.n_stage):
                if count[i][1] >= self.n_micro:
                    continue
                put_item = None
                if count[i][1] >= count[i][0]:
                    put_item = 0
                elif i == self.n_stage - 1:
                    put_item = 1
                else:
                    if end_time[self.get_id(0, 1, i + 1, count[i][1])] >= 0:
                        put_item = 1
                    elif count[i][0] < self.n_micro:
                        if i == 0:
                            put_item = 0
                        elif end_time[self.get_id(0, 0, i - 1, count[i][0])] >= 0:
                            put_item = 0
                if put_item is None:
                    continue
                # check mem before putting f
                while mem[i] + self.fbw_mem[0] > self.max_mem:
                    assert len(pending_w[i]) > 0
                    put_w(i)
                fa_id = -1
                if put_item == 0 and i > 0:
                    fa_id = self.get_id(0, 0, i - 1, count[i][0])
                if put_item == 1 and i < self.n_stage - 1:
                    fa_id = self.get_id(0, 1, i + 1, count[i][1])
                while len(pending_w[i]) > 0 and fa_id >= 0 and end_time[fa_id] + self.c_cost >= cur_time[i] + self.fbw_cost[2]:
                    # fill the bubble
                    put_w(i)
                if len(pending_w[i]) > 0 and end_time[fa_id] + self.c_cost - cur_time[i] > get_max_stage_bubble(i) - stage_bubble[i]:
                    if fill_f:
                        put_w(i)
                put(0, put_item, i)

        for i in range(self.n_stage):
            while len(pending_w[i]) > 0:
                put_w(i)

        # for i in range(self.n_stage):
        #     print(stage_str[i])

        max_bubble = get_max_stage_bubble()
        expected_time = sum(self.fbw_cost) * self.n_micro * 2
        bubble_rate = max_bubble / expected_time
        # print("%6.4f" % bubble_rate, "->", stage_bubble)
        if max_approved_bubble < 0 or max_bubble < max_approved_bubble:
            _schedule, _end_time, _max_bubble = self.try_v_schedule(
                fill_f=fill_f, fill_b=fill_b,
                approved_bubble=stage_bubble,
            )
            if _max_bubble < max_bubble:
                return _schedule, _end_time, _max_bubble
        pass  # silenced bubble print
        return schedule, end_time, max_bubble

    def print_details(self, end_time, print_scaling=1):
        for stage in range(self.n_stage):
            stage_str = ['.'] * int(max(end_time) / print_scaling)
            for _cat in range(3):
                for _chunk in range(2):
                    for _micro in range(self.n_micro):
                        _id = self.get_id(_cat, _chunk, stage, _micro)
                        if end_time[_id] < 0:
                            continue
                        end = int(end_time[_id] / print_scaling)
                        start = int(
                            (end_time[_id] - self.fbw_cost[_cat]) / print_scaling)
                        for j in range(start, end):
                            if j == start or j == end - 1:
                                stage_str[j] = "FfBbWw"[_cat * 2 + _chunk]
                            elif j == start + 1:
                                if _micro >= 10:
                                    stage_str[j] = str(_micro // 10)
                                else:
                                    stage_str[j] = str(_micro)
                            elif j == start + 2 and _micro >= 10:
                                stage_str[j] = str(_micro % 10)
                            else:
                                stage_str[j] = "-"
            _str = ""
            for _c in stage_str:
                _str += _c
            print(_str)

    def create_schedule(self, config):
        schedule, end_time, max_bubble = None, None, None
        expected_time = sum(self.fbw_cost) * self.n_micro * 2
        for fill_b in [True, False]:
            for fill_f in [True, False]:
                _schedule, _end_time, _max_bubble = self.try_v_schedule(
                    fill_b=fill_b, fill_f=fill_f
                )
                # print("")
                if max_bubble is None or _max_bubble < max_bubble:
                    max_bubble = _max_bubble
                    schedule = _schedule
                    end_time = _end_time

        bubble_rate = max_bubble / (expected_time + max_bubble)
        _ = ("%2d %3d, [%5d %5d %5d %5d], %6d -> %6.4f" % (self.n_stage, self.n_micro,
             *self.fbw_cost, self.c_cost, self.max_mem // self.f_mem, bubble_rate))

        local_order = [[] for _ in range(self.n_stage)]
        for stage in range(self.n_stage):
            for _cat_, _chunk_, _micro_ in schedule[stage]:
                chunk_index = _chunk_
                chunk = _chunk_ if _cat_ == 0 else config.max_chunks - 1 - _chunk_
                if _cat_ in (0, 1):
                    assert config.max_chunks == 2
                else:
                    assert _cat_ == 2
                layer_group_idx = config.n_stages * chunk
                if chunk % 2 == 0:
                    layer_group_idx += stage
                else:
                    layer_group_idx += config.n_stages - 1 - stage
                local_order[stage].append(ScheduledNode(
                    type=[F, B, W][_cat_],
                    chunk=chunk,
                    stage=stage,
                    microbatch=_micro_,
                    layer_group_idx=layer_group_idx,
                ))
        return local_order


# ===== passes.py =====


def run_schedule_passes(
    config: GraphConfig,
    local_order: List[List[ScheduledNode]],
    post_validation=False,
    offload_time=None,
    validate=True,
) -> List[List[ScheduledNode]]:
    pre_validate(local_order)
    local_order = add_send_recv_peer_stage(config, local_order)
    local_order = add_time(config, local_order)
    if offload_time is not None:
        local_order = add_offload(config, local_order, offload_time)
    # TODO: Remove run_communication_passes once we confirm the new impl works.
    # local_order = run_communication_passes(config, local_order, post_validation)
    local_order = add_communication_nodes_without_sorting(
        config, local_order, post_validation)
    # print_schedule(local_order)  # silenced
    if validate:
        validate_communication(local_order)
    return local_order


def viz_node(node: ScheduledNode):
    short = True
    if short:
        name_map = {
            'F': 'F',
            'B': 'B',
            'W': 'W',
            'BW': 'B',
            'R': 'R',
            'SEND_FORWARD': 'SF',
            'RECV_FORWARD': 'RF',
            'SEND_BACKWARD': 'SB',
            'RECV_BACKWARD': 'RB',
            'POST_VALIDATION': 'PV',
            'RECV_POST_VALIDATION': 'RPV',
            'SEND_POST_VALIDATION': 'SPV',
            'OFFLOAD_SEND_START': 'OSS',
            'OFFLOAD_SEND_END': 'OSE',
            'OFFLOAD_RECV_PREP': 'ORP',
            'OFFLOAD_RECV_START': 'ORS',
            'OFFLOAD_RECV_END': 'ORE',
            'OFFLOAD_BARRIER': 'OB',
        }
        n = name_map[node.type.value]
        func = n.lower() if node.chunk == 0 else n.upper()
        return f"{func}{node.microbatch}"
    func = node.type.value.lower() if node.chunk == 0 else node.type.value.upper()
    recv = f"r{node.recv_peer_stage}" if node.recv_peer_stage is not None else ""
    send = f"s{node.send_peer_stage}" if node.send_peer_stage is not None else ""
    return f"{recv}{func}{node.microbatch}{send}"


def print_schedule(res):
    for nodes in res:
        ns = ' '.join(map(viz_node, nodes))
        print(ns)


def pre_validate(local_order: List[List[ScheduledNode]]):
    for stage, nodes in enumerate(local_order):
        for n in nodes:
            assert stage == n.stage, f"stage not correct: expected stage: {stage} node: {n}"


def add_send_recv_peer_stage(
    config: GraphConfig,
    local_order: List[List[ScheduledNode]],
) -> List[List[ScheduledNode]]:
    nodes = sum(local_order, [])
    node_map = {node.get_key(): node for node in nodes}

    for n in nodes:
        prev_key = n.get_prev_key(config.num_layer_groups())
        if prev_key is None:
            continue
        if prev_key not in node_map:
            raise ValueError(
                f"Cannot find prev node {n.get_key()} depends on {prev_key}")
        prev_node = node_map[prev_key]
        if prev_node.stage == n.stage:
            continue
        prev_node.send_peer_stage = n.stage
        n.recv_peer_stage = prev_node.stage
    return local_order


def add_time(config: GraphConfig, local_order: List[List[ScheduledNode]]) -> List[List[ScheduledNode]]:
    if local_order[0][0].start_time is not None:
        return local_order

    nodes = sum(local_order, [])
    node_map = {node.get_key(): node for node in nodes}

    type_cost = {
        F: config.cost_f,
        B: config.cost_b,
        W: config.cost_w,
        BW: config.cost_b + config.cost_w,
        R: config.cost_f,
    }
    new_local_order = [[] for _ in local_order]
    completion_time = {}
    stage_curr_t = [0.0 for _ in local_order]

    stage_curr_index = [0 for _ in local_order]
    ct = 0
    while ct < len(nodes):
        found = False
        pending = []
        for stage in range(len(local_order)):
            if stage_curr_index[stage] >= len(local_order[stage]):
                continue
            node = local_order[stage][stage_curr_index[stage]]
            prev_compute_node = node.get_prev_key(config.num_layer_groups())
            if prev_compute_node is not None and prev_compute_node not in completion_time:
                pending.append((node.get_key(), prev_compute_node))
                continue
            stage_curr_index[stage] += 1
            t = stage_curr_t[stage]
            if prev_compute_node is not None:
                prev_t = completion_time[prev_compute_node]
                if node_map[prev_compute_node].stage != node.stage:
                    prev_t += config.cost_comm
                t = max(prev_t, t)
            compute_t = type_cost[node.type][node.stage]
            end_t = t + compute_t
            completion_time[node.get_key()] = end_t
            stage_curr_t[node.stage] = end_t

            new_local_order[node.stage].append(
                dataclasses.replace(
                    dataclasses.replace(node, completion_time=end_t),
                    start_time=t,
                )
            )
            found = True
            ct += 1
        if not found:
            print(
                f"ERROR: can't find next runnable node. stage_curr_index: {stage_curr_index} completed {completion_time}")
            for (node, prev) in pending:
                print(f"ERROR: Pending {node} {prev}")
            raise RuntimeError(f"Cannot find next runnable node.")

    assert len(new_local_order) == len(local_order)
    for new, prev in zip(new_local_order, local_order):
        assert len(new) == len(prev)
    return new_local_order


# ===== communication.py =====


class CommSet:
    def __init__(self):
        self.comm_id = {}
        self.comm_id_counter = 0


def run_communication_passes(
    config: GraphConfig,
    local_order: List[List[ScheduledNode]],
    post_validation: bool,
) -> List[List[ScheduledNode]]:
    comm_set = CommSet()
    # TODO: Remove this once we confirm add_post_validation_nodes_before_deadline works
    if post_validation:
        local_order = add_post_validation_nodes(config, comm_set, local_order)
    local_order = add_communication_nodes(config, comm_set, local_order)
    local_order = reorder_communication(config, comm_set, local_order)
    if post_validation:
        # local_order = add_post_validation_nodes_before_deadline(config, comm_set, local_order)
        local_order = tag_rollback_communication(config, local_order)
    return local_order


def get_post_validation_time(config: GraphConfig, stage, local_order: List[List[ScheduledNode]]):
    deadline_idx = next(i for i, n in enumerate(
        local_order[stage]) if n.type != F or n.chunk != 0)
    pv_id = min(2 * (config.n_stages - 1 - stage), config.n_micro - 1)
    pv_id = min(pv_id, deadline_idx - 1)
    end_node = next((n for n in local_order[stage]
                     if n.type == F and n.chunk == 0 and n.microbatch == pv_id and n.seq_split_idx == 0), None)
    assert end_node, f"node of first chunk not found. stage {stage} microbatch {pv_id}"
    end_time = end_node.completion_time
    func_type = local_order[stage][pv_id].type
    cost = config.get_cost(stage, func_type)
    return end_time - cost - config.cost_comm


def add_post_validation_nodes(
        config: GraphConfig,
        comm_set: CommSet,
        local_order: List[List[ScheduledNode]]) -> List[List[ScheduledNode]]:
    assert len(local_order) == config.n_stages

    pv_types = [
        FuncType.RECV_POST_VALIDATION,
        FuncType.SEND_POST_VALIDATION,
        FuncType.POST_VALIDATION,
    ]
    post_validation_time = 0
    for stage in range(config.n_stages - 1, -1, -1):
        pv_time = get_post_validation_time(config, stage, local_order)
        post_validation_time = max(post_validation_time, pv_time)
        for it in pv_types:
            if stage == 0 and it == FuncType.SEND_POST_VALIDATION:
                continue
            if stage == config.n_stages - 1 and it == FuncType.RECV_POST_VALIDATION:
                continue
            comm_peer_stage = None
            if it == FuncType.SEND_POST_VALIDATION:
                comm_peer_stage = stage - 1
            elif it == FuncType.RECV_POST_VALIDATION:
                comm_peer_stage = stage + 1
            local_order[stage].append(ScheduledNode(
                type=it,
                chunk=0,  # Only one chunk even for ZBV
                stage=stage,
                microbatch=0,
                seq_split_idx=0,  # No sequence split for post validation
                start_time=post_validation_time,
                completion_time=post_validation_time,
                comm_peer_stage=comm_peer_stage,
            ))
            comm_set.comm_id[local_order[stage][-1]] = comm_set.comm_id_counter
            comm_set.comm_id_counter += 1
    return local_order


@dataclasses.dataclass(eq=True, frozen=True)
class CommPair:
    send_node: ScheduledNode
    recv_node: ScheduledNode
    recv_deadline: ScheduledNode

    def __post_init__(self) -> None:
        assert self.send_node
        assert self.recv_node
        assert self.recv_deadline


def add_post_validation_nodes_before_deadline(
        config: GraphConfig,
        local_order: List[List[ScheduledNode]]) -> Tuple[List[List[ScheduledNode]], List[CommPair]]:
    assert len(local_order) == config.n_stages

    pv_types = [
        FuncType.POST_VALIDATION,
        FuncType.RECV_POST_VALIDATION,
        FuncType.SEND_POST_VALIDATION,
    ]

    comm_pairs = []
    next_stage_send = None
    post_validation_time = -math.inf
    last_deadline = None
    for stage in range(config.n_stages - 1, -1, -1):
        last_post_validation_time = post_validation_time
        ddl_idx, ddl_node = next((
            (i, n) for i, n in enumerate(local_order[stage])
            if n.type.is_computation() and (n.type != F or n.chunk != 0)))
        insert_idx, origin_node = next((
            (i, n) for i, n in enumerate(local_order[stage][:ddl_idx])
            # POST_VALIDATION needs to run after any existing SEND with the same start_time,
            # or it will produce the following schedules:
            # stage0:  PL S
            # stage1:  SPL
            # All 3 nodes have the same start_time.
            # But S could possibly pop first when inserting RECVs, which pop the PL,
            # leaving the RPL inserted after PL, which is invalid.
            #
            # There could be a gap because of communication
            # so completion_time of previous node can be less than last_post_validation_time
            # so need to use start_time of next node.
            if n.start_time > last_post_validation_time),
            (ddl_idx, ddl_node)
        )
        if insert_idx > 0:
            pv_time = local_order[stage][insert_idx - 1].completion_time
        else:
            pv_time = origin_node.start_time
        if last_deadline:
            assert pv_time < last_deadline.completion_time,                  """completion_time of POST_VALIDATION needs to be strictly less than
                the completion_time of last deadline node, which is the start_time of RECV of current deadline node,
                or the the RECV of current deadline node could go before POST_VALIDATION
                """
        last_deadline = ddl_node
        post_validation_time = max(last_post_validation_time, pv_time)

        send_node, recv_node, post_vali_node = None, None, None
        for it in pv_types:
            if stage == 0 and it == FuncType.SEND_POST_VALIDATION:
                continue
            if stage == config.n_stages - 1 and it == FuncType.RECV_POST_VALIDATION:
                continue

            comm_peer_stage = None
            if it == FuncType.SEND_POST_VALIDATION:
                comm_peer_stage = stage - 1
            elif it == FuncType.RECV_POST_VALIDATION:
                comm_peer_stage = stage + 1
            comm_pair_id = None
            # Use negative int for post validation communication
            if it == FuncType.SEND_POST_VALIDATION:
                comm_pair_id = -stage
            elif it == FuncType.RECV_POST_VALIDATION:
                comm_pair_id = -(stage + 1)
            assert comm_pair_id is None or comm_pair_id < 0
            t = last_post_validation_time if it == FuncType.RECV_POST_VALIDATION else post_validation_time
            node = ScheduledNode(
                type=it,
                chunk=0,  # Only one chunk even for ZBV
                stage=stage,
                microbatch=0,
                # Need unique layer_group_idx to make sure
                # the keys of post_validation in each stage are different
                layer_group_idx=-stage,
                seq_split_idx=0,  # No sequence split for post validation
                start_time=t,
                completion_time=t,
                comm_peer_stage=comm_peer_stage,
                comm_pair_id=comm_pair_id,
            )
            if it == FuncType.POST_VALIDATION:
                post_vali_node = node
            elif it == FuncType.RECV_POST_VALIDATION:
                recv_node = node
            else:
                assert it == FuncType.SEND_POST_VALIDATION
                send_node = node

        deadline_node = send_node or post_vali_node
        if next_stage_send:
            comm_pairs.append(
                CommPair(next_stage_send, recv_node, deadline_node))
        next_stage_send = send_node
        # POST_VALIDATION goes after SEND.
        # Return the RECVs.
        local_order[stage].insert(insert_idx, post_vali_node)
        if send_node:
            local_order[stage].insert(insert_idx, send_node)

    assert len(comm_pairs) == len(local_order) - 1
    return local_order, comm_pairs


def add_communication_nodes_without_sorting(
    config: GraphConfig,
    local_order: List[List[ScheduledNode]],
    post_validation: bool,
) -> List[List[ScheduledNode]]:
    local_order, comm_pairs = insert_send_nodes(config, local_order)
    if post_validation:
        local_order, post_validation_comm_pairs = add_post_validation_nodes_before_deadline(
            config, local_order)
        comm_pairs.extend(post_validation_comm_pairs)
    local_order = insert_recv_nodes(config, local_order, comm_pairs)
    if post_validation:
        local_order = tag_rollback_communication(config, local_order)
    return local_order


def insert_send_nodes(
    config: GraphConfig,
    local_order: List[List[ScheduledNode]]
) -> Tuple[List[List[ScheduledNode]], List[CommPair]]:
    assert len(local_order) == config.n_stages
    node_map = {n.get_key(): n for n in sum(local_order, [])}
    comm_pair_id = 0
    new_local_order = [[n for n in stage_nodes] for stage_nodes in local_order]

    comm_pairs = []

    for stage in range(config.n_stages):
        for node in local_order[stage]:
            assert stage == node.stage, f"Invalid node stage {stage} {node}"
            if node.type not in (F, B, BW):  # no communication for W
                continue
            cat_str = "FORWARD" if node.type == F else "BACKWARD"

            def create_communicate_node(send_recv, compute_node, comm_peer_stage, t, comm_direction, comm_pair_id):
                # noinspection PyTypeChecker
                return ScheduledNode(
                    type=FuncType(send_recv + cat_str),
                    chunk=compute_node.chunk,
                    stage=compute_node.stage,
                    microbatch=node.microbatch,
                    seq_split_idx=node.seq_split_idx,
                    layer_group_idx=compute_node.layer_group_idx,
                    start_time=t,
                    completion_time=t,  # TODO: consider comm cost in completion time
                    comm_direction=comm_direction,
                    comm_peer_stage=comm_peer_stage,
                    comm_pair_id=comm_pair_id,
                )

            if node.recv_peer_stage is None or node.recv_peer_stage == node.stage:
                pass
            else:
                if node.recv_peer_stage + 1 == node.stage or (node.stage == 0 and node.recv_peer_stage == config.n_stages - 1):
                    # recv from prev
                    send_direction = CommDirection.NEXT
                    recv_direction = CommDirection.PREV
                else:
                    # recv from next
                    assert node.recv_peer_stage == node.stage + \
                        1 or (node.recv_peer_stage == 0 and node.stage == config.n_stages -
                              1),                          f"Invalid send-recv stages {node.recv_peer_stage} {node.stage}"
                    send_direction = CommDirection.PREV
                    recv_direction = CommDirection.NEXT
                peer = node_map[node.get_prev_key(config.num_layer_groups())]
                assert peer.stage == node.recv_peer_stage
                send_node = create_communicate_node(
                    "SEND_", peer, stage, peer.completion_time, send_direction, comm_pair_id)
                recv_node = create_communicate_node(
                    "RECV_", node, peer.stage, peer.completion_time, recv_direction, comm_pair_id)
                comm_pairs.append(
                    CommPair(send_node, recv_node, recv_deadline=node))
                comm_pair_id += 1

                send_stage_nodes = new_local_order[send_node.stage]
                send_compute_pos = next((i for i, n in enumerate(
                    send_stage_nodes) if n.get_key() == peer.get_key()))
                insert_pos = send_compute_pos + 1
                # Some offload nodes may locate after the compute node,
                # but it's start_time is the same of the compute node,
                # which is less than the start_time of the SEND here.
                insert_pos = next((
                    i + insert_pos for i, n in enumerate(send_stage_nodes[insert_pos:])
                    if n.start_time >= send_node.start_time
                ), len(send_stage_nodes))
                send_stage_nodes.insert(insert_pos, send_node)

    return new_local_order, comm_pairs


def insert_recv_nodes(
    config: GraphConfig,
    local_order: List[List[ScheduledNode]],
    comm_pairs: List[CommPair],
) -> List[List[ScheduledNode]]:

    send_index_map = {
        p.send_node.get_key(): local_order[p.send_node.stage].index(p.send_node) for p in comm_pairs
    }

    # Add index to make sure the order is consistent with the order in each stage.
    def cmp_pair(a: CommPair, b: CommPair):
        sa, sb = a.send_node, b.send_node
        if sa.stage == sb.stage:
            return send_index_map[sa.get_key()] - send_index_map[sb.get_key()]
        elif sa.start_time == sb.start_time:
            # Let SEND_POST_VALIDATION go first
            a_type_rank = int(sa.type != FuncType.SEND_POST_VALIDATION)
            b_type_rank = int(sb.type != FuncType.SEND_POST_VALIDATION)
            return a_type_rank - b_type_rank
        return sa.start_time - sb.start_time

    # This sorting preserves the original order if start_time are the same,
    # which preserve the same behaviour of previous time-sorting based implementation for non-zb schedules.
    comm_pairs.sort(key=functools.cmp_to_key(cmp_pair))
    start_indices = [0 for _ in local_order]
    new_local_order = local_order

    for pair in comm_pairs:
        send_node = pair.send_node
        recv_node = pair.recv_node
        recv_deadline = pair.recv_deadline

        send_stage_nodes = new_local_order[send_node.stage]
        start = start_indices[send_node.stage]
        send_pos = next((i + start for i, n in enumerate(
            send_stage_nodes[start:]) if n.get_key() == send_node.get_key()))
        assert send_pos >= start
        start_indices[send_node.stage] = send_pos + 1

        # Pop the communication from offload to avoid conflict
        while True:
            idx, offload_barrier = next((
                (i + start, n) for i, n in enumerate(send_stage_nodes[start:send_pos])
                if n.type.has_offload_barrier()
            ), (None, None))
            if not offload_barrier:
                break
            start = idx + 1

            peer_stage = offload_barrier.stage ^ 1
            peer_start = start_indices[peer_stage]
            peer_node_idx = None
            peer_nodes = local_order[peer_stage][peer_start:]
            for i, n in enumerate(peer_nodes):
                if n.type.is_send():
                    break
                if n.type.has_offload_barrier():
                    peer_node_idx = i + peer_start
                    break

            peer_nodes_str = ' '.join(map(viz_node, peer_nodes))
            assert peer_node_idx,                  f"cannot find peer offload barrier. Tried to find peer of {offload_barrier} in stage {peer_stage} nodes: {peer_nodes_str}"
            start_indices[peer_stage] = peer_node_idx + 1

        recv_stage_nodes = new_local_order[recv_node.stage]
        start = start_indices[recv_node.stage]
        # There shouldn't be timespan overlap for non-communication nodes.
        recv_pos = next(
            (i + start for i, n in enumerate(recv_stage_nodes[start:])
                if (recv_node.start_time <= n.completion_time
                    # Recv should go before its consumer node.
                    or n.get_key() == recv_deadline.get_key()
                    or n.type.is_send() or n.type.has_offload_barrier())  # Avoid cross dependency.
             ))
        recv_stage_nodes.insert(recv_pos, recv_node)
        start_indices[recv_node.stage] = recv_pos + 1

        stage_nodes_str = ' '.join(map(viz_node, recv_stage_nodes))
        assert any(n for n in recv_stage_nodes[recv_pos+1:] if n.get_key() == recv_deadline.get_key(
        )),              f"Cannot find recv consumer node after recv: stage {recv_node.stage} recv {viz_node(recv_node)} consumer {viz_node(recv_deadline)} nodes: {stage_nodes_str}"

    assert len(new_local_order) == config.n_stages
    return new_local_order


def add_communication_nodes(
        config: GraphConfig,
        comm_set: CommSet,
        local_order: List[List[ScheduledNode]]) -> List[List[ScheduledNode]]:
    assert len(local_order) == config.n_stages
    node_map = {n.get_key(): n for n in sum(local_order, [])}
    comm_pair_id = 0
    for stage in range(config.n_stages):
        comm_nodes = []
        for node in local_order[stage]:
            assert stage == node.stage, f"Invalid node stage {stage} {node}"
            if node.type not in (F, B, BW):  # no communication for W
                continue
            cat_str = "FORWARD" if node.type == F else "BACKWARD"

            comm_nodes.append([])
            stage_comm_nodes = comm_nodes[-1]

            def communicate(send_recv, compute_node, comm_peer_stage, t, comm_direction, comm_pair_id):
                # noinspection PyTypeChecker
                stage_comm_nodes.append(ScheduledNode(
                    type=FuncType(send_recv + cat_str),
                    chunk=compute_node.chunk,
                    stage=compute_node.stage,
                    microbatch=node.microbatch,
                    seq_split_idx=node.seq_split_idx,
                    layer_group_idx=compute_node.layer_group_idx,
                    start_time=t,
                    completion_time=t,  # TODO: consider comm cost in completion time
                    comm_direction=comm_direction,
                    comm_peer_stage=comm_peer_stage,
                    comm_pair_id=comm_pair_id,
                ))

            if node.recv_peer_stage is None or node.recv_peer_stage == node.stage:
                pass
            else:
                if node.recv_peer_stage + 1 == node.stage or (node.stage == 0 and node.recv_peer_stage == config.n_stages - 1):
                    # recv from prev
                    send_direction = CommDirection.NEXT
                    recv_direction = CommDirection.PREV
                else:
                    # recv from next
                    assert node.recv_peer_stage == node.stage + \
                        1 or (node.recv_peer_stage == 0 and node.stage == config.n_stages -
                              1),                          f"Invalid send-recv stages {node.recv_peer_stage} {node.stage}"
                    send_direction = CommDirection.PREV
                    recv_direction = CommDirection.NEXT
                peer = node_map[node.get_prev_key(config.num_layer_groups())]
                assert peer.stage == node.recv_peer_stage
                communicate("SEND_", peer, stage,
                            peer.completion_time, send_direction, comm_pair_id)
                communicate("RECV_", node, peer.stage,
                            peer.completion_time, recv_direction, comm_pair_id)
                comm_pair_id += 1

        for stage_comm_nodes in comm_nodes:
            for comm_node in stage_comm_nodes:
                local_order[comm_node.stage].append(comm_node)
                comm_set.comm_id[local_order[comm_node.stage]
                                 [-1]] = comm_set.comm_id_counter
            if len(stage_comm_nodes) > 0:
                comm_set.comm_id_counter += 1
    assert len(local_order) == config.n_stages
    return local_order


def reorder_communication(
    config: GraphConfig,
    comm_set: CommSet,
    local_order: List[List[ScheduledNode]],
) -> List[List[ScheduledNode]]:
    assert len(
        local_order) == config.n_stages, f"unexpected num stages {len(local_order)}"
    for stage in range(config.n_stages):
        non_comm_nodes = [n for n in local_order[stage]
                          if not n.type.is_communication() and not n.type.is_post_validation_related()]

        # For nodes with the same timestamp on the same stage, communication will be prioritized.
        def even_breaker(x: ScheduledNode):
            # Compute and Offload nodes are always delayed.
            # This requires the sorting to be stable
            # so that it won't change the order of non-communication nodes.
            if not x.type.is_communication():
                return comm_set.comm_id_counter
            # For comm nodes, order by their unique comm id
            return comm_set.comm_id[x]

        local_order[stage] = list(sorted(
            local_order[stage], key=lambda x: (x.start_time, even_breaker(x))
        ))
        # If a recv with intersects with previous computation, reorder them so that recv
        # is executed before computation and hence can be overlapped.
        for i in range(len(local_order[stage])):
            if i > 0 and local_order[stage][i - 1].type.is_computation() and local_order[stage][i].type.is_recv() and not local_order[stage][i].type.is_post_validation_related() and local_order[stage][i].start_time <= local_order[stage][i - 1].completion_time:
                (local_order[stage][i], local_order[stage][i - 1]
                 ) = (local_order[stage][i - 1], local_order[stage][i])
        # print([(x.type, x.start_time, x.completion_time) for x in local_order[stage]])

        # The reordering must not reorder the origin non-comm nodes.
        new_non_comm_nodes = [n for n in local_order[stage]
                              if not n.type.is_communication() and not n.type.is_post_validation_related()]
        assert len(new_non_comm_nodes) == len(non_comm_nodes)
        for n, o in zip(new_non_comm_nodes, non_comm_nodes):
            assert n == o, f"{n} | {o}"
    return local_order


def tag_rollback_communication(
        config: GraphConfig,
        local_order: List[List[ScheduledNode]]) -> List[List[ScheduledNode]]:
    local_order_with_rollback = [[] for _ in range(config.n_stages)]
    for rank in range(config.n_stages):
        rollback_comm = set()
        if rank > 0:
            for node in local_order[rank - 1]:
                if node.type == FuncType.POST_VALIDATION:
                    break
                if node.type == FuncType.SEND_FORWARD:
                    rollback_comm.add(node.microbatch)
                assert node.type not in (
                    FuncType.RECV_BACKWARD, FuncType.SEND_BACKWARD),                      f"found {node.type} before POST_VALIDATION"
                if node.type in (FuncType.RECV_FORWARD, FuncType.SEND_FORWARD):
                    assert node.chunk == 0, f"found node with chunk > 0 before POST_VALIDATION: {node}"
        for node in local_order[rank]:
            # The second chunk should go after the post validation op.
            need_rollback = node.chunk == 0
            if node.type == FuncType.RECV_FORWARD and node.microbatch in rollback_comm and need_rollback:
                rollback = True
                rollback_comm.remove(node.microbatch)
            else:
                rollback = False
            local_order_with_rollback[rank].append(
                dataclasses.replace(node, rollback=rollback))
        assert len(rollback_comm) == 0
        # for node in local_order_with_rollback[rank]:
        #     print(f"{node.type}-{node.minibatch}-{int(node.rollback)}", end=', ')
        # print()
    return local_order_with_rollback


def validate_communication(local_order: List[List[ScheduledNode]], debug=False):
    # Fuse kernel
    fused_comm = []
    n_comm = 0
    for nodes in local_order:
        comms = []
        curr_comm = set()
        for n in nodes:
            if n.type.is_send() or n.type.is_recv():
                assert n not in curr_comm
                curr_comm.add(n)
                continue
            if curr_comm:
                comms.append(curr_comm)
                n_comm += len(curr_comm)
                curr_comm = set()
        if curr_comm:
            comms.append(curr_comm)
            n_comm += len(curr_comm)
        fused_comm.append(comms)
    assert len(fused_comm) == len(local_order)

    stage_curr_index = [0 for _ in fused_comm]
    ct = 0
    last_found = True
    while ct < n_comm:
        found = False
        pending_comm = {}
        for stage in range(len(fused_comm)):
            if stage_curr_index[stage] >= len(fused_comm[stage]):
                continue

            # Copy it as we need to modify it inside the loop.
            curr_fused_nodes = list(fused_comm[stage][stage_curr_index[stage]])
            for node in curr_fused_nodes:
                assert node.stage == stage, f"stage: {stage} node: {node}"

                if debug and last_found:
                    print_remaining_nodes(fused_comm)

                assert node.comm_peer_stage is not None
                # Different chunk for interleaved pipeline parallel
                peer_key = node.comm_pair_id
                if peer_key not in pending_comm:
                    node_key = node.comm_pair_id
                    pending_comm[node_key] = node
                    last_found = False
                    continue

                found = True
                last_found = True
                ct += 2
                peer = pending_comm.pop(peer_key)
                for n in [node, peer]:
                    fused = fused_comm[n.stage][stage_curr_index[n.stage]]
                    fused.remove(n)
                    if not fused:
                        stage_curr_index[n.stage] += 1
        if not found:
            raise RuntimeError(
                f"Cannot find next runnable node. Pending: {pending_comm}")


def print_remaining_nodes(fused_comm):
    print(f"=" * 30)
    for _stage in range(len(fused_comm)):
        ss = []
        for fused in fused_comm[_stage]:
            if fused:
                ss.append(' '.join(viz_node(f) for f in fused))
        print(f"{_stage}: {','.join(ss)}")


# ============================================================================
# ZB-V 스케줄 빌더 (executor 진입점)
# ============================================================================

def build_zbv_schedule(p, m, mem_setup='min'):
    """ZB-V 스케줄 생성 (통신 노드 포함).

    Args:
        p: pipeline parallel size (n_stage)
        m: number of microbatches
        mem_setup: 'min'|'half'|'zb' (메모리 한도). 'min' = 1F1B 동급(pMB).

    Returns:
        local_order: list of length p. local_order[rank] = [ScheduledNode, ...]
                     ScheduledNode.type ∈ {F,B,W, SEND_FORWARD, RECV_FORWARD,
                                            SEND_BACKWARD, RECV_BACKWARD}
                     통신 노드는 comm_direction(NEXT/PREV), comm_peer_stage 포함.
    """
    # ZB-V는 device당 chunk 2개. mem_setup별 max_mem (fork zbv 기준).
    # f_mem=1 단위. min: 스케줄이 1F1B와 동급 peak가 되도록 fork가 정한 값.
    # fork 기본 max_mem = f_mem * n_stage * 2. min setup은 그 값으로 try_v_schedule.

    if mem_setup in ('v_min', 'v_half'):
        return build_vshape_schedule(p, m, mem_setup)
    if _os.environ.get('PP_SCHED_CACHE', '1') == '0':
        return _build_zbv_cached.__wrapped__(p, m, mem_setup)
    return _build_zbv_cached(p, m, mem_setup)


@functools.lru_cache(maxsize=None)
def _build_zbv_cached(p, m, mem_setup):
    if mem_setup == 'min':
        max_mem = p * 2      # V자 2 chunk 최소
    elif mem_setup == 'half':
        max_mem = p * 3
    else:  # 'zb'
        max_mem = p * 4

    cfg = GraphConfig(
        mem_f=[1.0]*p, mem_b=[0.0]*p, mem_w=[-1.0]*p,
        max_mem=[float(max_mem)]*p,
        cost_f=[1.0]*p, cost_b=[1.0]*p, cost_w=[1.0]*p, cost_comm=0.0,
        n_stages=p, n_micro=m, max_chunks=2,
    )
    pg = PipelineGraph(
        n_stage=p, n_micro=m,
        f_cost=1, b_cost=1, w_cost=1, c_cost=0,
        f_mem=1, b_mem=0, w_mem=-1,
        max_mem=max_mem,
    )
    local_order = pg.create_schedule(cfg)
    final = run_schedule_passes(cfg, local_order, post_validation=False,
                                offload_time=None, validate=True)
    return final

# Copyright (c) 2025. V-Min / V-Half schedule generation (offset-based).
#
# Paper: "Pipeline Parallelism with Controllable Memory" (Qi, Wan, Amar, Lin,
#         NeurIPS 2024).  Section 3.1 (offsets) + Appendix F (Table 9/10).
#
# WHY a new generator (and not the ported try_v_schedule):
#   try_v_schedule (the greedy ZB-V scheduler) asserts-fails for any max_mem < 2p,
#   i.e. it can ONLY reach the V-ZB point (= 1F1B memory, zero bubble). It cannot
#   produce the sub-1F1B memory schedules V-Min (M/3) and V-Half (M/2). Those are
#   defined by fixed building-block OFFSETS (delta0/delta1), not by memory-greedy
#   search. This module builds those building blocks directly.
#
# HOW it plugs in:
#   This module only produces the COMPUTE order (F/B/W ScheduledNode per stage).
#   Communication nodes / timing are added by the SAME run_schedule_passes used by
#   the existing V-ZB path (fairness: identical comm+timing machinery).
#
# TOPOLOGY (identical to the existing zbv executor):
#   rank r (0..d-1):  chunk0 = global stage r ,  chunk1 = global stage 2d-1-r
#   forward:  stage 0..d-1 (chunk0, rank 0..d-1) -> V-vertex on rank d-1 ->
#             stage d..2d-1 (chunk1, rank d-1..0), loss at rank0/chunk1
#   Repeating interval T = 6  (2F + 2B + 2W per device, unit costs).
#
# VALIDATED (standalone, d in {4,5,6,7,8,10}, m in {8,16,32}):
#   - node counts: exactly m of each (F/B/W) x (chunk0/chunk1) per rank
#   - deps: F < B < W for every (chunk, microbatch); cross-stage flow monotone
#   - peak activation (mem_f=+1, mem_w=-1): max over ranks == paper closed-form
#         V-Min  = ceil((d+2)/3) * M/d      (M = 2d)
#         V-Half = ceil((d+1)/2) * M/d
#     for ALL tested d (e.g. d=4: V-Min=4, V-Half=6; d=8: V-Min=8, V-Half=10).
#   - throughput (run through real add_time, cost_comm=0): stable phase is dense,
#     worst-stage bubble is CONSTANT in m (O(d), not O(n)) -> matches the paper's
#     "TF=TB=TW => O(d) bubble" property.
#
# KNOWN MINOR GAP:
#   For V-Min with d ≡ 2 (mod 3) (e.g. d=5, d=8) the per-device peak is not
#   perfectly balanced (some ranks peak below target), though max(peak)==target
#   so OOM-feasibility is exactly correct. This is a W empty-slot assignment
#   nuance; harmless for the "min latency subject to OOM-free" criterion. d=4
#   (our PP=4 hardware) and V-Half at every d are fully balanced. See _fill_w().

# NOTE: in the merged zbv_schedule.py these symbols already exist at module scope,
# so if you paste this INTO zbv_schedule.py, delete the import line above.


_T = 6  # repeating interval for V-shape (2F+2B+2W)


def _vshape_offsets(variant, d):
    """Offsets from Appendix F. Returns (delta0, delta1, vtx, loss, bot) where
       vtx  = delta(F0_d, F1_d)  : V-vertex turn on last device
       loss = delta(F1_1, B1_1)  : loss turn on first device
       bot  = delta(B1_d, B0_d)  : bottom turn on last device
    """
    if variant == 'v_min':                       # Table 9: delta0 = delta1 = 1
        loss = 3 if d % 3 == 0 else 1
        return 1, 1, 1, loss, 1
    if variant == 'v_half':                      # Table 10: delta0 = 2, delta1 = 1
        loss = 4 if d % 2 == 0 else 1
        return 2, 1, 2, loss, 1
    raise ValueError(f"unsupported vshape variant: {variant!r}")


def _base_times(d, variant):
    """Reference building-block cell times (mb=0), 1-indexed device i=1..d."""
    d0, d1, vtx, loss, bot = _vshape_offsets(variant, d)
    tF0 = {i: (i - 1) * d0 for i in range(1, d + 1)}       # F chunk0: dev 1->d
    tF1 = {d: tF0[d] + vtx}                                # V-vertex
    for j in range(d, 0, -1):                             # F chunk1: dev d->1
        tF1[j] = tF1[d] + (d - j) * d1
    tB1 = {1: tF1[1] + loss}                               # loss turn
    for j in range(1, d + 1):                            # B chunk1: dev 1->d
        tB1[j] = tB1[1] + (j - 1) * d0
    tB0 = {d: tB1[d] + bot}                                # bottom turn
    for i in range(d, 0, -1):                            # B chunk0: dev d->1
        tB0[i] = tB0[d] + (d - i) * d1
    return tF0, tF1, tB1, tB0


def _fill_w(empty_slots, t_b):
    """Return the first time > t_b whose (time % T) is an empty slot.
       W fills the grid cells left empty by F/B (paper Appendix F note)."""
    t = t_b + 1
    es = set(empty_slots)
    while t % _T not in es:
        t += 1
    return t


def build_vshape_order(p, m, variant):
    """Build the compute-only schedule for V-Min / V-Half.

    Returns local_order: list of length p; local_order[stage] = [ScheduledNode..]
    containing only F/B/W nodes in execution order. Feed this to
    run_schedule_passes(...) to add SEND/RECV nodes and timing.
    """
    tF0, tF1, tB1, tB0 = _base_times(p, variant)
    local_order = [[] for _ in range(p)]

    for i in range(1, p + 1):
        r = i - 1
        # mod-T slot each F/B occupies within a repeating period
        fb_slot = {tF0[i] % _T, tF1[i] % _T, tB1[i] % _T, tB0[i] % _T}
        assert len(fb_slot) == 4, (
            f"V-{variant}: F/B slot collision on rank {r} (slots={sorted(fb_slot)}). "
            f"offset table needs a per-d adjustment for this device count."
        )
        # the 2 slots W must fill
        empty = sorted(set(range(_T)) - fb_slot)

        cells = []  # (abs_time, FuncType, chunk, microbatch)
        for n in range(m):
            off = n * _T
            tf0, tf1 = tF0[i] + off, tF1[i] + off
            tb1, tb0 = tB1[i] + off, tB0[i] + off
            # W chunk1 after B chunk1
            tw1 = _fill_w(empty, tb1)
            # W chunk0 after B chunk0
            tw0 = _fill_w(empty, tb0)
            if tw0 == tw1:                                 # keep both W distinct
                tw0 = _fill_w(empty, tw0)
            cells += [(tf0, F, 0, n), (tf1, F, 1, n),
                      (tb1, B, 1, n), (tb0, B, 0, n),
                      (tw1, W, 1, n), (tw0, W, 0, n)]

        # execution order = sort by abs time; tie-break F < B < W, chunk1 first
        order_key = {F: 0, B: 1, W: 2}
        cells.sort(key=lambda c: (c[0], order_key[c[1]], -c[2]))

        for (_t, typ, ch, n) in cells:
            # layer_group_idx must match the existing create_schedule() convention:
            #   chunk0 -> global stage r ; chunk1 -> global stage 2p-1-r
            lgi = r if ch == 0 else (2 * p - 1 - r)
            local_order[r].append(ScheduledNode(
                type=typ, stage=r, microbatch=n, chunk=ch,
                layer_group_idx=lgi, seq_split_idx=0,
            ))
    return local_order


@functools.lru_cache(maxsize=None)
def _build_vshape_cached(p, m, variant, placement):
    """순수 함수: (p, m, variant, placement) -> local_order.

    CACHING IS SAFE because the executor only READS the returned nodes
    (node.type / .chunk / .microbatch / .comm_direction). ScheduledNode is a
    mutable dataclass, so if any future executor mutates a node in place it will
    corrupt every later iteration -- keep the executor read-only.
    """
    cfg = GraphConfig(
        mem_f=[1.0] * p, mem_b=[0.0] * p, mem_w=[-1.0] * p,
        max_mem=[float(2 * p)] * p,
        cost_f=[1.0] * p, cost_b=[1.0] * p, cost_w=[1.0] * p, cost_comm=0.0,
        n_stages=p, n_micro=m, max_chunks=2,
    )
    local_order = build_vshape_order(p, m, variant)
    sched = run_schedule_passes(cfg, local_order, post_validation=False,
                                offload_time=None, validate=True)
    if placement == 'lazy':
        from megatron.core.pipeline_parallel.comm_placement import defer_recv_nodes
        sched = defer_recv_nodes(sched, validate=True)
    return sched


def build_vshape_schedule(p, m, variant):
    """variant in {'v_min','v_half'} -> offset generator + shared comm passes."""
    # env는 캐시 키에 포함되지 않으므로 반드시 함수 밖에서 해석해 인자로 넘긴다.
    placement = _os.environ.get('PP_RECV_PLACEMENT', 'asap')
    assert placement in ('asap', 'lazy'), (
        f"PP_RECV_PLACEMENT must be 'asap' or 'lazy', got {placement!r}"
    )
    if _os.environ.get('PP_SCHED_CACHE', '1') == '0':      # 캐싱 이전 동작 재현
        return _build_vshape_cached.__wrapped__(p, m, variant, placement)
    return _build_vshape_cached(p, m, variant, placement)
