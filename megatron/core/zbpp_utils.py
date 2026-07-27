# Copyright (c) 2025. ZB split-backward weight gradient store (lightweight port).
#
# fork(sail-sg/zero-bubble-pipeline-parallelism)의 WeightGradStore를
# 우리 환경(Megatron-Core core_v0.17.1, TP=1, --no sequence-split)에 맞게 경량화한 버전.
#
# 변경점:
#   - num_seq_splits 의존성 제거: queue를 [num_chunks][1] 로 고정 (seq_split_idx 항상 0)
#   - get_args() 의존 최소화: chunk 수만 parallel_state에서 읽음
#   - is_supported() 게이트는 executor에서 별도 검증하므로 여기서는 단순 토글만 제공
#
# 사용 흐름 (executor에서):
#   B 노드: with set_split_bw(True): backward_step(...)  →  flush(chunk)
#   W 노드: pop(chunk)
#   iteration 끝: assert_empty()

import queue
from contextlib import contextmanager

from megatron.core import parallel_state


class WeightGradStore:
    """Deferred weight-gradient (W) store for zero-bubble schedules.

    split_bw()가 True인 동안 layers.py의 fusion backward가 wgrad GEMM을
    즉시 실행하지 않고 (weight, pre_func, func) 튜플을 cache에 적재한다.
    flush()가 cache를 chunk별 FIFO queue로 옮기고, pop()이 한 묶음을 꺼내 실행한다.
    """

    should_split_bw = False
    cache = []
    weight_grad_queue = None  # lazy init: [chunk] -> Queue

    @classmethod
    def lazy_init(cls):
        if cls.weight_grad_queue is not None:
            return
        num_chunks = parallel_state.get_virtual_pipeline_model_parallel_world_size() or 1
        # chunk id => Queue  (seq split 제거: 단일 큐)
        cls.weight_grad_queue = [queue.Queue() for _ in range(num_chunks)]

    @classmethod
    def split_bw(cls):
        return cls.should_split_bw

    @classmethod
    def enable_split_bw(cls):
        cls.should_split_bw = True

    @classmethod
    def disable_split_bw(cls):
        cls.should_split_bw = False

    @classmethod
    @contextmanager
    def set_split_bw(cls, enabled: bool):
        prev = cls.should_split_bw
        cls.should_split_bw = enabled
        try:
            yield
        finally:
            cls.should_split_bw = prev

    @classmethod
    def put(cls, weight, pre_func, func):
        """layers.py backward에서 호출. wgrad 실행 클로저를 cache에 적재."""
        assert cls.split_bw(), "WeightGradStore.put called outside split_bw context"
        cls.cache.append((weight, pre_func, func))

    @classmethod
    def queue_size(cls, chunk=0):
        cls.lazy_init()
        return cls.weight_grad_queue[chunk].qsize()

    @classmethod
    def flush(cls, chunk=0):
        """현재 마이크로배치(B 한 번)에서 쌓인 cache를 chunk 큐에 1엔트리로 적재.

        split_bw 컨텍스트가 이미 닫힌 뒤(backward_step_input에서 with 블록 밖)
        호출되므로 split_bw() 상태에 의존하지 않는다. cache에 쌓인 것을 그대로
        큐로 옮긴다. cache가 비어 있어도(해당 B에서 wgrad 미생성) 안전하게 빈
        엔트리를 넣어 B와 W의 1:1 대응을 유지한다.
        """
        cls.lazy_init()
        import os
        if os.environ.get('ZBV_DEBUG') == '1':
            rank = parallel_state.get_pipeline_model_parallel_rank()
            print(f"[WGS] rank{rank} flush chunk={chunk} n_closures={len(cls.cache)}", flush=True)
        cls.weight_grad_queue[chunk].put(cls.cache)
        cls.cache = []

    @classmethod
    def pop(cls, chunk=0):
        """chunk 큐에서 한 마이크로배치치 wgrad GEMM 실행 (weight.main_grad에 누적)."""
        cls.lazy_init()
        if cls.weight_grad_queue[chunk].qsize() == 0:
            rank = parallel_state.get_pipeline_model_parallel_rank()
            raise Exception(f"WeightGradStore.pop on empty queue: rank {rank} chunk {chunk}")
        stored_grads = cls.weight_grad_queue[chunk].get()
        for weight, pre_func, func in stored_grads:
            func(*pre_func(async_op=False))

    @classmethod
    def assert_empty(cls):
        """iteration 종료 시 정합성 가드: B로 적재한 wgrad = W로 소진한 wgrad."""
        rank = parallel_state.get_pipeline_model_parallel_rank()
        assert len(cls.cache) == 0, f"cache not empty at iteration end. rank {rank}"
        if cls.weight_grad_queue is None:
            return
        for chunk, q in enumerate(cls.weight_grad_queue):
            assert q.empty(), (
                f"WeightGradStore queue not empty: rank {rank} chunk {chunk} "
                f"len {q.qsize()}"
            )

    @classmethod
    def reset(cls):
        """테스트/검증용: 상태 완전 초기화."""
        cls.should_split_bw = False
        cls.cache = []
        cls.weight_grad_queue = None