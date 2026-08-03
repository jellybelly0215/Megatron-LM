#!/usr/bin/env bash
# wgrad correctness check for Hanayo: run the references and the policy with a
# SINGLE shared argument list, then compare.
#
# WHY A SCRIPT AND NOT THREE COMMANDS. The comparison is only valid if the runs
# differ in exactly one thing: PIPELINE_SCHEDULE. Hand-writing each command is how
# a condition goes missing -- the most expensive class of defect in this project so
# far (BITPIPE_IMPLEMENTATION.md §3.4). Here COMMON[] is written once, and the only
# per-policy variation is the schedule name, the virtual-chunk flag and the output
# directory. If you need to change a training arg, change it in ONE place and rerun
# everything, never just one leg.
#
# MANDATORY CONDITIONS, all encoded below:
#   --attention-dropout 0 --hidden-dropout 0   megatron defaults to 0.1 for both.
#       With dropout on, the same weights give cos +0.994 / rel 3.3e-1 -- which
#       looks like a structural bug and is not one. Measured control, §1.7.
#   --load ... --finetune                      identical weights by construction,
#       instead of relying on _set_random_seed(seed + 100*pp_rank) happening to
#       draw the same values under different chunk shapes.
#   --transformer-impl local                   WeightGradStore's deferred wgrad
#       closure lives in the local layers.py path.
#   --seed 1234, same --data-path              same microbatch contents.
#   --save-wgrads-interval 1                   dumps per-rank wgrads at iter 1.
#
# USAGE
#   bash run_hanayo_wgrad.sh            # zb_v + hanayo + 1f1b, then compare
#   POLICIES="zb_v hanayo" bash run_hanayo_wgrad.sh
#   NLAYERS=16 CKPT=zb_verify/ckpt_h768_L16 bash run_hanayo_wgrad.sh
set -uo pipefail

OUT=${OUT:-zb_verify}
NLAYERS=${NLAYERS:-8}
CKPT=${CKPT:-zb_verify/ckpt_h768}
GBS=${GBS:-8}                  # M = GBS / MBS. Hanayo needs M >= 2*PP = 8.
MBS=${MBS:-1}
PP=4
# A leg is label:schedule:vp. Hanayo runs at more than one W, so the policy name
# alone does not identify a leg -- vp = 2W is part of the configuration and part
# of the output path. Keeping them in one string means the label, the schedule and
# the chunk count cannot drift apart.
#   W=1 (vp=2) is the one that must be BIT-IDENTICAL to zb_v: same layout, single
#   replica. W=3 (vp=6) has a different chunk count, so the per-chunk wgrad
#   accumulation order differs and bit-identity is not the expectation there.
LEGS=${LEGS:-"zb_v:zb_v:2 hanayo_w1:hanayo:2 hanayo_w3:hanayo:6 1f1b:1f1b:0"}
DATA=${DATA:-/autopp/data/common_pile/my-gpt3_00_text_document}
VOCAB=${VOCAB:-/autopp/data/common_pile/bpe/vocab.json}
MERGES=${MERGES:-/autopp/data/common_pile/bpe/merges.txt}

M=$((GBS / MBS))
# Outputs are namespaced by (L, M). Fixed paths meant the M=4 negative control
# OVERWROTE the logs and wgrad dumps of the passing L=16/M=8 run -- a diagnostic
# destroying the evidence of the thing it was diagnosing. Namespacing is the fix;
# do not "simplify" it back.
TAG="L${NLAYERS}_M${M}"
if [ "$M" -lt $((PP * 2)) ]; then
  echo "NOTE: M=$M < 2*PP=$((PP*2)). hanayo will (correctly) refuse this."
  echo "      Useful as the guard's negative control; not for the comparison."
fi

# ---- written ONCE. Split deliberately. ----
# MODEL[] must be IDENTICAL between the checkpoint-creation run and every
# comparison run: it defines the tensor shapes the checkpoint contains. Keeping
# it in one array is what stops the two from drifting -- the L=16 failure was
# exactly a drift of this kind (the checkpoint simply did not exist for L=16, and
# every run silently initialised randomly instead).
MODEL=(
  --num-layers "$NLAYERS" --hidden-size 768 --num-attention-heads 12
  --seq-length 1024 --max-position-embeddings 1024
  --pipeline-model-parallel-size "$PP" --tensor-model-parallel-size 1 --bf16
  --untie-embeddings-and-output-weights
  --tokenizer-type GPT2BPETokenizer
  --vocab-file "$VOCAB" --merge-file "$MERGES" --data-path "$DATA"
  --transformer-impl local --no-masked-softmax-fusion
)
# TRAIN[] is everything that must match between the COMPARISON legs but not the
# checkpoint. --attention-dropout / --hidden-dropout default to 0.1 in megatron;
# with dropout on, the same weights give cos +0.994 / rel 3.3e-1, which looks like
# a structural bug and is not one (measured control, §1.7).
TRAIN=(
  --no-check-for-nan-in-loss-and-grad
  --micro-batch-size "$MBS" --global-batch-size "$GBS"
  --attention-dropout 0 --hidden-dropout 0
  --train-iters 1 --log-interval 1
  --eval-interval 1000000 --eval-iters 0 --split 100,0,0
  --lr 1e-4 --seed 1234
)
# Only the comparison legs load weights and dump wgrads.
WGRAD=(
  --load "$CKPT" --finetune
  --save-interval 1000000 --no-save-optim --no-save-rng --save-wgrads-interval 1
)

# ---- MAKE_CKPT=1: build the checkpoint this NLAYERS needs, then stop ----
# Uses 1f1b: stock layout, no custom branch, and dist-checkpointing is
# layout-agnostic so any policy would do. bitpipe would NOT (its two replicas
# duplicate every shard and validate_sharding_integrity rejects the save).
if [ "${MAKE_CKPT:-0}" = "1" ]; then
  echo "=== creating checkpoint for L=$NLAYERS at $CKPT (policy 1f1b) ==="
  mkdir -p "$CKPT"
  CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 \
  PIPELINE_SCHEDULE=1f1b \
  torchrun --nproc_per_node=$PP pretrain_gpt.py \
    "${MODEL[@]}" "${TRAIN[@]}" --save "$CKPT" --save-interval 1 \
    2>&1 | tee "$OUT/mkckpt_L$NLAYERS.txt"
  rc=${PIPESTATUS[0]}
  # POSITIVE check. A missing metadata file is exactly what made the L=16 run
  # meaningless, and it is silent, so confirm the file is there rather than
  # assuming a zero exit means saved.
  if [ "$rc" -ne 0 ] || [ ! -f "$CKPT/latest_checkpointed_iteration.txt" ]; then
    echo "FATAL: checkpoint was NOT written (exit=$rc)."
    echo "  looked for $CKPT/latest_checkpointed_iteration.txt"
    exit 1
  fi
  echo "OK: $CKPT/latest_checkpointed_iteration.txt ="\
       "$(cat "$CKPT/latest_checkpointed_iteration.txt")"
  echo "Now rerun without MAKE_CKPT to do the comparison."
  exit 0
fi


# The checkpoint must exist before any comparison leg runs. megatron treats a
# missing --load path as "start from random" with a warning and keeps going, and
# that failure is INVISIBLE to the primary leg: zb_v and hanayo have identical
# chunk shapes and share _set_random_seed(seed + 100*pp_rank), so they draw the
# SAME random weights and still compare bit-identical. Only a differently-shaped
# reference (1f1b) sees it, as cos ~ 0 with |b|/|a| ~ 1. MEASURED at L=16: all
# three legs warned "will not load any checkpoints", zb_v-vs-hanayo reported
# OK=197 DIFF=0, and the comparison carried no information whatsoever.
if [ ! -f "$CKPT/latest_checkpointed_iteration.txt" ]; then
  echo "FATAL: no usable checkpoint at '$CKPT'"
  echo "  (missing latest_checkpointed_iteration.txt)"
  echo "  megatron would warn and initialise randomly, and the hanayo-vs-zb_v"
  echo "  leg would still report bit-identical PASS -- a meaningless one."
  echo "  Create one:  MAKE_CKPT=1 NLAYERS=$NLAYERS CKPT=$CKPT bash $0"
  exit 1
fi

# ---- per-policy: ONLY the schedule, the chunk flag and the output dir ----
# 1f1b is single-chunk: no virtual-chunk flag at all.
# zb_v / hanayo are VP=2 in a V; --num-layers-per-virtual-pipeline-stage
# derives vp_size = L / (PP * n), so n = L/(PP*2) gives vp_size = 2. This is the
# SAME flag sweep_pp.py uses for the V-shape family -- verify with the
# configuration you will actually measure, not a different one.
# --num-layers-per-virtual-pipeline-stage n derives vp_size = L/(PP*n), so
# n = L/(PP*vp) gives exactly vp chunks. This is the same flag sweep_pp.py uses
# for hanayo and for the V-shape family -- verify with the configuration you will
# actually measure, not a different one.
vp_flag() {
  [ "$1" = "0" ] && return
  echo "--num-layers-per-virtual-pipeline-stage $((NLAYERS / (PP * $1)))"
}

for leg in $LEGS; do
  pol_label=${leg%%:*}
  rest=${leg#*:}
  sched=${rest%%:*}
  vp=${rest##*:}
  if [ "$vp" != "0" ] && [ $((NLAYERS % (PP * vp))) -ne 0 ]; then
    echo "SKIP $pol_label: L=$NLAYERS is not divisible by PP*vp = $((PP*vp))."
    echo "     Hanayo needs L % (PP*2W) == 0; use NLAYERS=24 for W in {1,3}."
    continue
  fi
  pol=$pol_label
  d="$OUT/C_${pol}_$TAG"
  mkdir -p "$d"
  echo "=================================================================="
  echo "  $pol_label  (PIPELINE_SCHEDULE=$sched, vp=$vp)  L=$NLAYERS  M=$M  ->  $d"
  echo "=================================================================="
  # shellcheck disable=SC2046
  CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 \
  PIPELINE_SCHEDULE="$sched" \
  torchrun --nproc_per_node=$PP pretrain_gpt.py \
    "${MODEL[@]}" "${TRAIN[@]}" "${WGRAD[@]}" $(vp_flag "$vp") --save "$d/ckpt" \
    2>&1 | tee "$OUT/C_${pol}_$TAG.txt"
  rc=${PIPESTATUS[0]}
  echo "[$pol] exit=$rc"
  # Hanayo has NO M >= 2*PP bound -- M % PP == 0 is the only requirement, so it
  # covers the M=4 column that dualpipev cannot. There is therefore no guard
  # negative control to run here.
  # E4's discriminator (_is_loss_rank -> print_rank_last). ONLY meaningful when
  # the leg actually finished: a crashed run has no loss line for the obvious
  # reason, and blaming that on _is_loss_rank points at the wrong code -- the
  # §3.2 mislabelling trap. So gate it on rc == 0.
  if [ "$rc" -eq 0 ]; then
    loss_line=$(grep -o "lm loss: [0-9.E+-]*" "$OUT/C_${pol}_$TAG.txt" | tail -1)
    if [ -n "$loss_line" ]; then
      echo "[$pol] $loss_line"
    else
      echo "[$pol] WARNING: finished with rc=0 but no 'lm loss' in the log."
      echo "        For hanayo / zb_v that means _is_loss_rank did not route"
      echo "        print_rank_last to PP rank 0 (E4)."
    fi
  fi

  if [ "$rc" -ne 0 ]; then
    echo "[$pol] FAILED (rc=$rc) -- stop here."
    echo "        First lines of the failure:"
    grep -nE "Traceback|Error|error:|Assertion" "$OUT/C_${pol}_$TAG.txt" \
        | head -5 | sed 's/^/          /'
    echo "        A missing leg makes every comparison below A missing leg makes every comparison below"
    echo "        meaningless, and 'no output' reads the same as 'passed'."
    exit 1
  fi
done

echo
echo "=================================================================="
echo "  COMPARE"
echo "=================================================================="
# PRIMARY: hanayo W=1 vs zb_v. Byte-identical LAYOUT (verified per (rank, chunk)
# at L=24 and L=32), single replica, and verify_hanayo.py asserts the per-chunk
# wgrad order is ascending in microbatch -- so BIT-IDENTICAL is the expectation,
# not 1~2 ulp. rtol 0.
if [[ "$LEGS" == *zb_v* && "$LEGS" == *hanayo_w1* ]]; then
  echo "--- hanayo W=1 vs zb_v   (rtol 0: bit-identical expected) ---"
  python3 layer_wgrad_compare.py \
    --a "$OUT/C_zb_v_$TAG"      --map-a vshape --vp-a 2 \
    --b "$OUT/C_hanayo_w1_$TAG" --map-b vshape --vp-b 2 \
    --iter 1 --pp "$PP" --nlayers "$NLAYERS" --rtol 0
fi

# W=3 vs zb_v. Same LAYOUT FAMILY but a different chunk count, so the per-chunk
# wgrad accumulation is split six ways instead of two and fp32 reassociation is
# expected. Use rtol 1e-5 and read the DIAGNOSIS, not the verdict: if rel does not
# change when M doubles it is reassociation; if it grows with M it is structural.
if [[ "$LEGS" == *zb_v* && "$LEGS" == *hanayo_w3* ]]; then
  echo
  echo "--- hanayo W=3 vs zb_v   (rtol 1e-5: different chunk count) ---"
  python3 layer_wgrad_compare.py \
    --a "$OUT/C_zb_v_$TAG"      --map-a vshape --vp-a 2 \
    --b "$OUT/C_hanayo_w3_$TAG" --map-b vshape --vp-b 6 \
    --iter 1 --pp "$PP" --nlayers "$NLAYERS" --rtol 1e-5
fi

# SECONDARY: W=1 vs 1f1b. Different LAYOUT, same weights (both --load the same
# checkpoint), so this additionally exercises the layer-index mapping end to end
# -- something the zb_v leg cannot see, because zb_v and hanayo W=1 share it.
if [[ "$LEGS" == *1f1b* && "$LEGS" == *hanayo_w1* ]]; then
  echo
  echo "--- hanayo W=1 vs 1f1b   (different layout, same weights) ---"
  python3 layer_wgrad_compare.py \
    --a "$OUT/C_1f1b_$TAG"      --map-a staircase --vp-a 1 \
    --b "$OUT/C_hanayo_w1_$TAG" --map-b vshape    --vp-b 2 \
    --iter 1 --pp "$PP" --nlayers "$NLAYERS" --rtol 0
fi

cat <<'NOTE'

------------------------------------------------------------------
READING THE OUTPUT

  expected:  OK=<all>  DIFF=0   cos median=+1.000   |b|/|a| median=1.000
             RESULT: PASS
             and NO duplicate keys reported for hanayo.

  dups: chimera/bitpipe EXPECT duplicates (two replicas) and their agreement is
        the evidence that the replica all-reduce ran. Hanayo is coverage x1,
        so any duplicate is a BROKEN layout. Stop if you see one.

  rel != 0: do NOT reach for the "fp32 reassociation" explanation used for
        chimera (1.3e-7~1.8e-7) and bitpipe (2.2e-7). Those split a stage's
        gradient across two devices and re-sum it; Hanayo does not. Suspect,
        in order: (1) per-chunk wgrad pop order, (2) the microbatch stream,
        (3) dropout actually being 0 in BOTH legs -- grep the logs.

  cos ~ +0.994 with rel ~ 3.3e-1 is the dropout-on signature (measured control).
  cos ~ 0 with |b|/|a| ~ 1 is DIFFERENT WEIGHTS: --load did not take. OBSERVED at
        L=16 -- and note what it looked like: the hanayo-vs-zb_v leg still
        reported bit-identical PASS, because those two share chunk shapes and
        therefore draw the SAME random weights. The 1f1b leg is the only thing
        that can see it. That is what the second leg is for; do not drop it.

  L=8 puts ONE layer in each chunk, which hides layer-offset UNIT errors. Rerun
  with NLAYERS=16 (and a matching checkpoint) before believing a PASS.
------------------------------------------------------------------
NOTE