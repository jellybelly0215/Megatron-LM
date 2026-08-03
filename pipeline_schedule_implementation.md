# Pipeline Schedule 구현 문서 — Megatron-LM core 0.17.0

본 프로젝트는 "No Universal Winner" 연구를 위해 7개 pipeline-parallel 스케줄을
Megatron-LM에 통합했다. 그중 **1F1B와 Interleaved 1F1B는 mcore에 기본 제공**되며,
나머지 **5개(GPipe, Looped BFS, ZB-H1, ZB-H2, ZB-V)를 본 작업에서 구현**했다.
이 문서는 그 5개의 구현 방식을 기록한다.

스케줄 선택은 환경변수 `PIPELINE_SCHEDULE`로 하며, `schedules.py`의 `_pp_schedule(config)`가
이를 읽어 분기한다. 공통 측정 조건: `--transformer-impl local`,
`gradient_accumulation_fusion ON`, PP=4, NCCL_P2P_DISABLE=1.

---

## 0. 공통 기반: Zero-Bubble의 핵심 메커니즘 (B/W 분리)

ZB-H1/H2/V는 모두 backward를 **B(input gradient)**와 **W(weight gradient)**로 분리하는
데 의존한다. 표준 backward는 한 번에 dgrad+wgrad를 계산하지만, zero-bubble은 W를 나중으로
미뤄 파이프라인 버블을 메운다.

### WeightGradStore (`weight_grad_store.py`)
W(weight gradient GEMM)를 보류·실행하는 큐. 핵심 API:
- `enable()/disable()`: 이 구간의 backward에서 wgrad를 즉시 계산하지 말고 closure로 보류.
- `put(fn)`: wgrad closure를 staging cache에 적재.
- `flush(mb, chunk)`: 이번 backward가 만든 cache 전체를 chunk별 FIFO 큐에 봉인.
- `pop(chunk)`: 해당 chunk의 가장 오래된 W를 꺼내 실행.

**chunk keying 규칙** (sail-sg runtime 정렬): `put()`은 chunk를 안 정한다. 한 B action이
만든 모든 closure를 cache에 모았다가 `flush(chunk=c)`가 통째로 chunk c의 큐에 봉인한다.
put 시점에 전역 VP rank로 chunk를 정하면 노드 실행 경계에서 closure가 옆 chunk 큐로 누출될
수 있어 불안정하다. 단일 chunk 스케줄(1F1B, ZB-H1/H2)은 전부 chunk=0으로 flush되어 기존
동작과 동일하다.
- (주의) `backward_step_input/backward_step_weight`의 chunk 기본값은 **0**이어야 한다.
  None이면 H1/H2의 flush(None) 적재와 pop(0)/has_pending(0) 확인이 어긋나 "unpopped W
  queue" assert가 난다.

### wgrad closure (`layers.py`, LinearWithGradAccumulationAndAsyncCommunication.backward)
backward에서 `zb_active = WeightGradStore.is_enabled()`이면 wgrad GEMM을 즉시 안 하고
closure로 만들어 `WeightGradStore.put()`에 넣는다. closure는 `w=weight`를 forward 시점에
캡처하므로, 큐 분리는 **실행 순서만** 바꾸고 어느 weight에 누적되는지는 안 바꾼다(정확성
보존). `gradient_accumulation_fusion`이 ON이어야 하며(closure가 `weight.main_grad`에
fused-accum), 그래서 ZB 정책은 fusion 필수다.

### split-backward 헬퍼 (`schedules.py`)
- `backward_step_input(...)`: `WeightGradStore.enable()` 후 backward_step 실행 → dgrad만
  나오고 wgrad는 closure로 보류됨 → `flush(mb, chunk)`로 봉인. = **B**.
- `backward_step_weight(config, chunk)`: `WeightGradStore.pop(chunk)`로 보류된 wgrad
  GEMM 실행. = **W**.

---

## 1. GPipe (`PIPELINE_SCHEDULE=gpipe`)

**위치**: `forward_backward_pipelining_without_interleaving` (non-interleaved executor).

**구현**: 가장 단순. 1F1B executor에서 warmup 개수를 최대로 설정:
```python
if _pp_schedule(config) == 'gpipe':
    num_warmup_microbatches = num_microbatches      # 모든 F를 먼저
    num_microbatches_remaining = 0                  # steady(1F1B) 구간 없음
```
이러면 모든 microbatch의 forward를 먼저 다 수행하고(activation을 전부 쌓음), 그 뒤 모든
backward를 몰아서 한다 — 정확히 GPipe의 "all-forward-then-all-backward". 1F1B 대비 메모리
peak이 높고(모든 activation 동시 보유) 버블도 크지만, 비교 baseline으로 포함.

**특징**: B/W 분리 없음(표준 backward). 단일 chunk.

---

## 2. Looped BFS (`PIPELINE_SCHEDULE=looped_bfs`)

**위치**: `forward_backward_pipelining_with_interleaving` (interleaved executor 공유).

**구현**: interleaved 1F1B executor에서 microbatch 그룹 크기를 최대로:
```python
if _pp_schedule(config) == 'looped_bfs':
    config.microbatch_group_size_per_vp_stage = num_microbatches
```
표준 interleaved는 VP stage를 좁은 group_size로 번갈아 처리(DFS-ish)하지만, looped_bfs는
group_size를 전체 microbatch로 키워 **각 VP chunk가 모든 microbatch를 한 번에 BFS 순서로**
훑게 한다. 같은 interleaved 코드 경로를 쓰므로 로그에 "interleaved schedule" 메시지가 함께
출력된다(정상).

**특징**: VP(model chunking) 사용. B/W 분리 없음. interleaved와 F/B 순서만 다른 변형.

---

## 3. ZB-H1 (`PIPELINE_SCHEDULE=zb_h1_exec`)

**위치**: `forward_backward_pipelining_without_interleaving`의 **action executor** 분기
(`_sched in ('zb_h1_exec','zb_h2_exec')`).

**스케줄 생성** (`schedule_actions.py`): sail-sg zero-bubble greedy scheduler를 verbatim
포팅. `generate_actions('zb_h1', pp, rank, M)`가 (kind, mb) action 리스트 반환. kind ∈
{F, B, W}. ZB-H1의 메모리 cap = **p** (peak in-flight = p microbatches, p=PP).
```python
_CAP = {'zb_h1': lambda p: p, 'zb_h2': lambda p: 2*p - 1}
```

**executor**: action 리스트를 순회하며 F→`forward_step`+send/recv, B→`backward_step_input`
(dgrad, wgrad 보류), W→`backward_step_weight`(보류된 wgrad 실행). B와 W를 분리해 W를 버블에
채워 넣는 것이 zero-bubble의 핵심.

**주의 — 이름**: 반드시 `zb_h1_exec`로 호출해야 action executor에 진입한다. (구버전엔
`zb_h1` 인라인 휴리스틱(`pending_count>=2`)도 있었으나, H2와 일관성을 위해 둘 다 exec 경로로
통일.)

**특징**: 단일 chunk(len(model)==1). VP 인자 없음. fusion 필수.

---

## 4. ZB-H2 (`PIPELINE_SCHEDULE=zb_h2_exec`)

**위치**: ZB-H1과 동일한 action executor. 차이는 메모리 cap뿐:
ZB-H2의 cap = **2p-1** (더 공격적으로 forward를 미리 채워 버블을 더 줄임, 메모리 더 씀).

**중요한 함정** (해결됨): `PIPELINE_SCHEDULE=zb_h2`(접미사 없음)는 executor에 도달하지 못하고
표준 1F1B 루프로 **silent fall-through**한다(에러 없이 1F1B로 측정됨). executor 진입 조건이
`zb_h2_exec` 이름이기 때문. 반드시 `zb_h2_exec`로 호출. (검증: ZBH-EXEC-PATH 계측으로
`zb_h2_exec`=entered, `zb_h2`=FELL THROUGH 확인.)

**특징**: 단일 chunk. ZB-H1과 같은 메커니즘, cap만 2p-1.

---

## 5. ZB-V (`PIPELINE_SCHEDULE=zb_v`)

가장 복잡. V-shape 레이아웃으로 각 rank가 **2개 model chunk**를 갖는다. chunk0은 정방향
(low→high rank), chunk1은 역방향(high→low). rank0이 V의 꼭대기로 embedding(chunk0 입력)과
loss(chunk1 출력)를 모두 가진다.

**위치**: 독립 executor `forward_backward_pipelining_zb_v` (schedules.py).

### 5.1 V-shape 레이아웃 (`logical_position.py`)
mcore의 layer 배치는 staircase(cyclic) 가정이라 V-shape와 안 맞는다. 그래서:
- `logical_is_first_stage`/`logical_is_last_stage`를 스케줄별 규칙(`_RULES`)으로 분기.
- ZB-V 규칙(`_zbv_first/_zbv_last`): first = rank0/chunk0(embedding), last =
  rank0/chunk1(loss). 표준(first=rank0, last=rank3)과 다름.
- `active_schedule_is_vshape()`로 V-shape 여부 판정.

### 5.2 데이터 게이트 (`pretrain_gpt.py`)
`get_batch`가 데이터를 로드할 rank를 정하는데, 기본 규칙은 V-shape를 모른다(모든 middle
rank가 데이터 소비 → activation 덮어씀). `_is_first_or_last_pipeline_stage` 헬퍼로 V-shape면
`logical_is_first_or_last_stage`(rank0의 두 chunk만 True)로 분기. 데이터 게이트 3곳 교체.

### 5.3 로컬 handoff (rank3, V의 바닥)
rank3은 chunk0(내려옴)과 chunk1(올라감)이 만나는 지점. chunk0 output→chunk1 input을 p2p가
아닌 **로컬 전달**:
- forward: `handoff_in = output_tensor.detach().to(config.pipeline_dtype)` — p2p가 끊는
  autograd 그래프를 수동 detach. pipeline_dtype 캐스팅으로 다른 rank의 chunk1(bf16
  recv_buf 입력)과 정밀도 일치.
- backward: chunk1 input_grad → `bwd_handoff` → chunk0 output_grad.

### 5.4 p2p dtype 캐스팅 (핵심 정확성 fix)
recv_buf는 항상 pipeline_dtype(bf16)인데, NCCL은 바이트만 복사하고 dtype 변환을 안 한다.
rank3 chunk1은 로컬 handoff(fp32)에서 와서 output도 fp32가 될 수 있어, send 직전 반드시
`st.to(config.pipeline_dtype)` 캐스팅(`_make_send_op`). 이것이 wgrad 무상관(cos~0) 버그의
진짜 원인이자 해결책.

### 5.5 chunk별 communicator
chunk0은 기존 pp_group, chunk1은 별도 `new_group`. 이는 **정확성 fix가 아니라 방어적 격리**
(belt-and-suspenders). 원래 cross-chunk FIFO mixing을 의심했으나 SERIAL 실험으로 기각됨 —
진짜 원인은 dtype. 독립 communicator 유지 이유: 서로 다른 PG를 한 batch_isend_irecv에
섞으면 위험하므로, fuse는 같은 chunk 내에서만.

### 5.6 WeightGradStore chunk 키잉
각 노드 실행 전 `_set_vp(chunk)`로 VP rank 설정. B는 `backward_step_input(..., chunk=c)`,
W는 `backward_step_weight(config, chunk=c)`로 chunk 명시 전달 → chunk0/chunk1 W가 안 섞임.

### 5.7 통신: blocking (fused 시도 후 기각)
ZB-V의 p2p는 blocking single send/recv(`_v_p2p`). fused single-call도 구현했으나
(`ZBV_FUSE_COMM=1`) comm-bound 환경에서 ~1.6배 느림 — ZB-V의 인터리브된 action에서 F-send와
same-group B-recv가 인접하지 않아 deferral bubble 발생. blocking이 default, fusion은 gated
OFF 보관.

### 5.8 제약
- 항상 2 chunk: `--num-layers-per-virtual-pipeline-stage = layers//(PP*2)`, layers%(PP*2)==0
  필요(small 12L 제외).
- `--transformer-impl local` 필수: 기본 TE impl에서 `setup_embeddings_and_output_layer`의
  all_reduce가 V-shape embedding 레이아웃과 충돌해 hang.
- `--untie-embeddings-and-output-weights` (검증 환경).

### 5.9 검증 (gradient-free)
V-shape↔staircase의 weight-init RNG 차이로 cross-run 수치 비교가 부적절해, gradient-free로:
- `zbv_schedule_check.py`: 스케줄 불변식 정적 검증 (PP×M 전 조합 PASS).
- `zbv_split_backward_check.py`: split(B/W) vs 표준 backward 비트 동등성 (rel=0.0, cos=+1.0).
- 통신 정합: dtype 캐스팅 후 send_norm==recv_norm.

---

## 요약 표

| 정책 | executor | VP | B/W 분리 | 메모리 cap | 주요 파일 |
|---|---|---|---|---|---|
| GPipe | non-interleaved | ✗ | ✗ | 전체 M | schedules.py |
| Looped BFS | interleaved | ✓ | ✗ | - | schedules.py |
| ZB-H1 | action executor | ✗ | ✓ | p | schedule_actions.py, weight_grad_store.py, layers.py |
| ZB-H2 | action executor | ✗ | ✓ | 2p-1 | (동일) |
| ZB-V | 독립 V executor | ✓(2) | ✓ | ~2·PP | + logical_position.py, pretrain_gpt.py |
| (1F1B) | non-interleaved | ✗ | ✗ | p | mcore 기본 |
| (Interleaved 1F1B) | interleaved | ✓ | ✗ | - | mcore 기본 |

## 공통 측정 조건 (공정성)
모든 정책: `--transformer-impl local`, `gradient_accumulation_fusion ON`, 동일 모델/배치/seq.
변수는 PIPELINE_SCHEDULE 하나뿐. non-interleaved는 프레임워크가 p2p overlap 미지원이라 전
정책 overlap OFF(유일 공존 regime).