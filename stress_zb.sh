#!/bin/bash
# ZB mbs 스트레스 테스트: M=16, 32에서 zb_h1/zb_h2 실행 + 1f1b 대조.
# 통신(NCCL TCP, P2P_DISABLE) 및 메모리(peak) 안정성 확인.
#
# 사용: bash stress_zb.sh
# 전제: verify_wgrad.py가 /autopp/Megatron-LM/ 에 있음.

set -e
cd /autopp/Megatron-LM

COMMON_ARGS="\
  --num-layers 8 --hidden-size 512 --num-attention-heads 8 \
  --seq-length 256 --max-position-embeddings 256 \
  --pipeline-model-parallel-size 4 --tensor-model-parallel-size 1 \
  --micro-batch-size 1 \
  --train-iters 1 --eval-interval 1000000 --eval-iters 0 --split 100,0,0 \
  --lr 1e-4 --seed 1234 \
  --tokenizer-type GPT2BPETokenizer \
  --vocab-file /autopp/data/common_pile/bpe/vocab.json \
  --merge-file /autopp/data/common_pile/bpe/merges.txt \
  --data-path /autopp/data/common_pile/my-gpt3_00_text_document \
  --save-interval 1000000 --save-wgrads-interval 1 \
  --no-masked-softmax-fusion --bf16"

ENV="CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1"

run() {
  local sched=$1
  local gbs=$2       # global-batch-size = M (mbs=1, PP=4, DP=1)
  local savedir=$3
  echo "=========================================================="
  echo ">>> RUN sched=$sched M=$gbs -> $savedir"
  echo "=========================================================="
  rm -rf "$savedir"
  env $ENV PIPELINE_SCHEDULE=$sched \
    torchrun --nproc_per_node=4 pretrain_gpt.py \
    $COMMON_ARGS --global-batch-size $gbs --save "$savedir" \
    2>&1 | tee "${savedir}_log.txt" | \
    grep -iE "max reserved|max allocated|error|traceback|assert|out of memory|RESULT|iteration.*1/" || true
}

for M in 16 32; do
  echo ""
  echo "################## M = $M ##################"
  run 1f1b  $M ./zb_stress/M${M}_1f1b
  run zb_h1 $M ./zb_stress/M${M}_zb_h1
  run zb_h2 $M ./zb_stress/M${M}_zb_h2

  echo ""
  echo "----- COMPARE M=$M zb_h1 vs 1f1b -----"
  python verify_wgrad.py ./zb_stress/M${M}_1f1b ./zb_stress/M${M}_zb_h1 || echo "H1 M=$M FAILED"
  echo ""
  echo "----- COMPARE M=$M zb_h2 vs 1f1b -----"
  python verify_wgrad.py ./zb_stress/M${M}_1f1b ./zb_stress/M${M}_zb_h2 || echo "H2 M=$M FAILED"
done

echo ""
echo "################## STRESS TEST DONE ##################"