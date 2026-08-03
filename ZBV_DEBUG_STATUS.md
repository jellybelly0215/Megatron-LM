# ZB-V 구현 디버깅 현황 — **해결 완료 + sweep 통합 완료** (2026-06-29)

## 한 줄 요약
ZB-V wgrad 폭발 → wgrad 무상관(cos~0)까지 추적해 **모든 버그 해결**. 진짜 원인은
(1) **chunk1 forward p2p의 dtype 불일치(fp32→bf16)**, (2) **데이터 로딩 게이트가 V-shape
미인식**. cross-run loss/wgrad 무상관은 ZB-V 버그가 아니라 **V-shape vs staircase의
weight-init RNG 차이**(별개 사안). 검증은 gradient-free(스케줄 정적 + split-backward
비트 동등성)로 완료. 이후 7정책 profiling sweep 통합 과정에서 추가 이슈 4건을 발견·해결.

## 최종 검증 (3축 PASS)
1. **스케줄 정적 검증** `zbv_schedule_check.py`: PP∈{2,4,6,8}×M∈{1,2,4,8,16} 전 조합 8개 불변식 PASS.
2. **통신 정합**: dtype 캐스팅 후 send_norm==recv_norm 전수 일치 (rank3→2 chunk1: 151.95→108.40 → 수정 후 151.95/151.95).
3. **split-backward 비트 동등성** `zbv_split_backward_check.py`: split(B/W) vs 표준 backward = rel=0.0, cos=+1.0 (단일 GPU).

## 해결된 핵심 버그 (ZB-V 정확성)

### 버그 1 — chunk1 forward p2p dtype 불일치 (cos~0의 직접 원인)
- rank3(V 바닥)는 chunk0→chunk1을 로컬 handoff(p2p 우회)로 넘겨 chunk1 input이 fp32.
  그 output도 fp32인데 recv_buf는 항상 bf16(pipeline_dtype) → NCCL 바이트 복사로 절반 손상.
  증거: send_head=[0.0801,-0.0471,0.6562] vs recv_head=[0.0,0.0801,0.0] (fp32 4B→bf16 2B 분할).
- **수정**: `_make_send_op`(구 `_v_p2p`)에서 send 직전 `st.to(config.pipeline_dtype)` 캐스팅.
- FIFO mixing 가설은 SERIAL(blocking) 실험으로 **기각** — 원인은 순서가 아니라 dtype.

### 버그 2 — 데이터 게이트 V-shape 미인식
- `get_batch`가 기본 `is_first_or_last_pipeline_stage`(interleaved 규칙)로 판단 → 모든 middle
  rank가 데이터 소비. V-shape는 embedding/loss가 rank0 두 chunk에만 있음.
- **수정**: `pretrain_gpt.py`에 `_is_first_or_last_pipeline_stage` 헬퍼 — vshape면
  `logical_is_first_or_last_stage`로, 아니면 기본 폴백. 데이터 게이트 3곳 교체.

### handoff dtype 일관성 (보강)
- handoff를 `output_tensor.detach().to(config.pipeline_dtype)`로 — rank3 chunk1도 다른 rank처럼
  bf16 입력 forward. 4-GPU 재검증: grad norm 2.666 = 캐스팅 전과 비트 동일(chunk0 output이 이미
  bf16이라 사실상 no-op, 안전벨트).

## sweep 통합 과정에서 발견·해결 (7정책 profiling)

### 이슈 A — `backward_step_input/weight`의 chunk 기본값 None → 0
- ZB-V용 chunk keying 도입 때 기본값을 None으로 바꿨는데, H1/H2 executor는 chunk 미전달 호출.
  → `flush(chunk=None)` 적재 vs `has_pending()/pop(chunk=0)` 확인 불일치 → "unpopped W queue
  (chunk=None): 8" assert. **수정**: 기본값 0으로. ZB-V는 chunk 명시 전달이라 무영향.

### 이슈 B — `PIPELINE_SCHEDULE=zb_h2`가 1F1B로 silent fall-through
- ZB-H2 executor는 `zb_h2_exec` 이름으로만 진입(schedules.py line 2627). `zb_h2`는 표준 1f1b
  루프로 조용히 떨어져 **1F1B로 측정됨**(에러 없음). ZB-H1은 인라인 휴리스틱(`zb_h1`,
  pending>=2)이 별도로 있어 우연히 동작. 검증: ZBH-EXEC-PATH 계측으로 `zb_h2_exec`=entered,
  `zb_h2`=FELL THROUGH 확인. **수정**: sweep `ZBH_POLICIES=['zb_h1_exec','zb_h2_exec']`로
  둘 다 action executor 경유(H1 cap=p, H2 cap=2p-1). 기존 zb_h1/zb_h2 sweep 행은 폐기.

### 이슈 C — ZB-V가 TransformerEngine impl에서 hang
- 기본 TE impl에서 `setup_embeddings_and_output_layer`의 all_reduce가 V-shape(loss/embedding이
  rank0)와 충돌 → rank0만 block, 나머지 spin (py-spy: rank0=language_module.py all_reduce,
  rank1=optimizer all_gather → 다른 단계 collective 데드락). **수정**: 모든 정책을
  `--transformer-impl local`로 통일. 6개 비-ZBV 정책도 local에서 sanity check 통과 확인.

### 이슈 D — 공정성: 측정 조건 통일
- 모든 정책 `--transformer-impl local` + `gradient_accumulation_fusion ON`(ZB 필수, 비-ZB도
  동작 확인). 변수는 스케줄 하나뿐. ZB-V는 small(12L) 제외(layers%(PP·2)≠0), medium 이상만.

## fused p2p 통신 — 시도 후 기각 (negative result, BLOCKING이 default)
- **동기**: 다른 6개 정책은 fused single-call(`send_forward_recv_backward` 등; interleaved는
  4-way)을 쓰는데 ZB-V만 분리 통신 → comm-bound TCP에서 불리 우려.
- **구현**: `_defer_send`/`_recv`/`_flush_pending`로 액션 N의 send를 N+1의 same-group recv와
  한 batch_isend_irecv로 fuse. communicator는 독립 유지(통합은 metric 인플레이션 + tag-less
  FIFO 위험 부활 + 서로 다른 PG 혼합 위험). dtype 캐스트·handoff·deallocate-after-send 전부 보존.
- **측정 (PP=4, comm-bound, 4×A30, medium M=8 steady)**: FUSE=0(blocking) ~420ms vs
  FUSE=1(fused) ~662ms → fused가 **~1.6× 느림**. grad norm은 비트 동일(정확성 무변).
- **원인**: ZB-V는 F/B/W를 잘게 인터리브해 한 chunk의 F-send와 same-group B-recv가 액션
  스트림에서 보통 인접하지 않음. send를 먼 recv까지 보류하면 downstream 입력이 지연 → deferral
  bubble이 줄인 rendezvous보다 큼. (1f1b의 fused는 같은 프로그램 지점의 동시 send+recv라 무지연
  — ZB-V엔 그 조건 불성립.)
- **결정**: BLOCKING이 default 측정 경로. fusion은 `ZBV_FUSE_COMM=1`로 gated OFF 보관(재현
  가능 + 미래 P2P-enabled 환경/타 정책 재사용). 공정성 기준은 "같은 횟수"가 아니라 "같은 규칙"
  — non-interleaved는 프레임워크가 overlap 미지원(line 2462 raise)이라 전 정책 overlap OFF가
  유일 공존 regime. blocking 2-rendezvous는 ZB-V 스케줄의 정직한 통신 비용이며 ZB paper 정의에
  충실. (paper 논거: "non-interleaved 스케줄은 p2p overlap 미지원이므로 전 정책 overlap 없이
  측정, ZB-V p2p도 fused로 시도했으나 comm-bound에서 더 느려 blocking 채택.")

## 보존 불변식 (fused 인프라 추가 후에도 전부 유지)
1. dtype 캐스트(`_make_send_op` 모든 send) — 진짜 fix
2. rank3 로컬 handoff: detach + pipeline_dtype + requires_grad 보존
3. loss seed(chunk1@rank0, grad None) 무변경
4. WeightGradStore chunk 키잉(`_set_vp`/명시 chunk 전달) 무변경
5. deallocate 예외(handoff/loss-start): handoff는 send 없음, loss-start은 on_done=None
6. deallocate-after-send: output deallocate를 send의 on_done 콜백으로 — send 완료 후 실행
   (blocking/fused 모두 "바이트 나간 후 free" 유지)

## 미해결 (sweep 무관, 추후)
- **lm_loss 미출력**: loss는 chunk1@rank0 forward_data_store에 정상 적재되나, training.py 로깅이
  물리적 last stage(rank3)에서 reduce/broadcast → V-shape에선 rank0에 loss가 있어 콘솔 미출력.
  sweep은 'elapsed time'만 파싱하므로 무관. training-curve 필요 시 로깅을 logical-last(rank0)로 분기.

## 환경/재현
- `--transformer-impl local`, VP=2(`--num-layers-per-virtual-pipeline-stage`=layers//(PP·2)),
  PP=4, --untie-embeddings-and-output-weights, bf16, gradient_accumulation_fusion ON.
- PIPELINE_SCHEDULE=zb_v, NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 (TCP), CUDA_DEVICE_MAX_CONNECTIONS=1.
- 검증 스크립트: zbv_schedule_check.py, zbv_split_backward_check.py.

## 결론
ZB-V 정확성 검증 완료(3축 PASS). 7정책 sweep 통합 완료(impl/fusion 통일, ZB-H exec 경로,
TE hang 회피). fused p2p는 comm-bound에서 더 느려 blocking 채택(negative result 문서화, gated
OFF 보관). 다음 정책(V-shape/bidirectional) 구현 시 fused 인프라 재사용 가능.