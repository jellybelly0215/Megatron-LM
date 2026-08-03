#!/usr/bin/env bash
# Sanity check all 6 non-ZBV policies under --transformer-impl local (Option A:
# unify impl across every policy so the only varying factor in the sweep is the
# schedule). ZB-V already passed under local, so it is excluded here.
#
# medium (24L / 1024H / 16heads), seq1024, mbs1/gbs8 (M=8), 5 iters.
# VP policies (interleaved_1f1b, looped_bfs) get nlpvps = 24/(4*vp); we use vp=2 -> 3.
# Each policy: clean GPUs first, run in background to a log, then tail.
set -u

COMMON="--num-layers 24 --hidden-size 1024 --num-attention-heads 16 \
--seq-length 1024 --max-position-embeddings 1024 \
--pipeline-model-parallel-size 4 --tensor-model-parallel-size 1 \
--transformer-impl local \
--micro-batch-size 1 --global-batch-size 8 \
--train-iters 5 --log-interval 1 --eval-interval 1000000 --eval-iters 0 \
--split 100,0,0 --lr 1e-4 \
--data-path /autopp/data/common_pile/my-gpt3_00_text_document \
--vocab-file /autopp/data/common_pile/bpe/vocab.json \
--merge-file /autopp/data/common_pile/bpe/merges.txt \
--tokenizer-type GPT2BPETokenizer \
--no-masked-softmax-fusion --bf16"

ENVV="NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 CUDA_DEVICE_MAX_CONNECTIONS=1"

run_one () {
    local pol="$1"; local extra="$2"; local log="/tmp/san_${pol}.log"
    echo "==================== $pol ===================="
    pkill -9 -f pretrain_gpt 2>/dev/null; pkill -9 -f torchrun 2>/dev/null; sleep 4
    eval "$ENVV PIPELINE_SCHEDULE=$pol timeout 150 torchrun --nproc_per_node=4 pretrain_gpt.py $COMMON $extra" > "$log" 2>&1
    local rc=$?
    # show convergence + any fatal error
    grep -E "iteration +[0-9]+/" "$log" | tail -3
    grep -iE "error|assert|traceback|out of memory" "$log" | tail -3
    echo "[$pol] exit=$rc  (0=ok, 124=timeout/hang)  log=$log"
    echo
}

# non-VP: gpipe, 1f1b, zb_h1, zb_h2  (no nlpvps)
run_one gpipe            ""
run_one 1f1b             ""
run_one zb_h1            ""
run_one zb_h2            ""
# VP: interleaved_1f1b, looped_bfs  (nlpvps = 24/(4*2) = 3)
run_one interleaved_1f1b "--num-layers-per-virtual-pipeline-stage 3"
run_one looped_bfs       "--num-layers-per-virtual-pipeline-stage 3"

echo "ALL 6 SANITY CHECKS DONE"
pkill -9 -f pretrain_gpt 2>/dev/null; pkill -9 -f torchrun 2>/dev/null