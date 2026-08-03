#!/usr/bin/env bash
# Verify the ACTION-DRIVEN executor path for ZB-H1 and ZB-H2.
#
# Bug found: PIPELINE_SCHEDULE=zb_h2 never reaches the ZB-H2 executor. The
# executor only triggers on the names 'zb_h1_exec'/'zb_h2_exec' (schedules.py
# line 2627), but the sweep passed 'zb_h2', which falls through to the plain
# 1F1B loop -> zb_h2 rows were silently measuring 1F1B. ZB-H1 happened to work
# only because it ALSO has an inline heuristic path keyed on 'zb_h1'.
#
# Fix direction: drive BOTH H1 and H2 through the executor (zb_h1_exec /
# zb_h2_exec) so they use the same generate_actions mechanism (H1 cap=p,
# H2 cap=2p-1) and neither relies on the inline heuristic. This script checks
# both executor names actually run under --transformer-impl local.
#
# medium (24L/1024H/16heads), seq1024, mbs1/gbs8 (M=8), 5 iters.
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
    local pol="$1"; local log="/tmp/exec_${pol}.log"
    echo "==================== $pol ===================="
    pkill -9 -f pretrain_gpt 2>/dev/null; pkill -9 -f torchrun 2>/dev/null; sleep 4
    eval "$ENVV PIPELINE_SCHEDULE=$pol timeout 150 torchrun --nproc_per_node=4 pretrain_gpt.py $COMMON" > "$log" 2>&1
    local rc=$?
    grep -E "iteration +[0-9]+/" "$log" | tail -3
    grep -iE "error|assert|traceback|out of memory|unpopped" "$log" | tail -5
    echo "[$pol] exit=$rc  (0=ok, 124=hang)  log=$log"
    echo
}

# These are the names the executor actually recognises:
run_one zb_h1_exec
run_one zb_h2_exec

echo "DONE. Compare medians: H1 (cap=p) vs H2 (cap=2p-1) should differ slightly;"
echo "both should differ from a plain 1F1B run if the executor is really engaged."
pkill -9 -f pretrain_gpt 2>/dev/null; pkill -9 -f torchrun 2>/dev/null