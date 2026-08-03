#!/usr/bin/env bash
# wgrad correctness check for DualPipeV: run the references and the policy with a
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
#   bash run_dualpipev_wgrad.sh            # zb_v + dualpipev + 1f1b, then compare
#   POLICIES="zb_v dualpipev" bash run_dualpipev_wgrad.sh
#   NLAYERS=16 CKPT=zb_verify/ckpt_h768_L16 bash run_dualpipev_wgrad.sh
set -uo pipefail

OUT=${OUT:-zb_verify}
NLAYERS=${NLAYERS:-8}
CKPT=${CKPT:-zb_verify/ckpt_h768}
GBS=${GBS:-8}                  # M = GBS / MBS. DualPipeV needs M >= 2*PP = 8.
MBS=${MBS:-1}
PP=4
POLICIES=${POLICIES:-"zb_v dualpipev 1f1b"}
DATA=${DATA:-/autopp/data/common_pile/my-gpt3_00_text_document}
VOCAB=${VOCAB:-/autopp/data/common_pile/bpe/vocab.json}
MERGES=${MERGES:-/autopp/data/common_pile/bpe/merges.txt}

M=$((GBS / MBS))
if [ "$M" -lt $((PP * 2)) ]; then
  echo "NOTE: M=$M < 2*PP=$((PP*2)). dualpipev will (correctly) refuse this."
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
# that failure is INVISIBLE to the primary leg: zb_v and dualpipev have identical
# chunk shapes and share _set_random_seed(seed + 100*pp_rank), so they draw the
# SAME random weights and still compare bit-identical. Only a differently-shaped
# reference (1f1b) sees it, as cos ~ 0 with |b|/|a| ~ 1. MEASURED at L=16: all
# three legs warned "will not load any checkpoints", zb_v-vs-dualpipev reported
# OK=197 DIFF=0, and the comparison carried no information whatsoever.
if [ ! -f "$CKPT/latest_checkpointed_iteration.txt" ]; then
  echo "FATAL: no usable checkpoint at '$CKPT'"
  echo "  (missing latest_checkpointed_iteration.txt)"
  echo "  megatron would warn and initialise randomly, and the dualpipev-vs-zb_v"
  echo "  leg would still report bit-identical PASS -- a meaningless one."
  echo "  Create one:  MAKE_CKPT=1 NLAYERS=$NLAYERS CKPT=$CKPT bash $0"
  exit 1
fi

# ---- per-policy: ONLY the schedule, the chunk flag and the output dir ----
# 1f1b is single-chunk: no virtual-chunk flag at all.
# zb_v / dualpipev are VP=2 in a V; --num-layers-per-virtual-pipeline-stage
# derives vp_size = L / (PP * n), so n = L/(PP*2) gives vp_size = 2. This is the
# SAME flag sweep_pp.py uses for the V-shape family -- verify with the
# configuration you will actually measure, not a different one.
vp_flag() {
  case "$1" in
    1f1b)             : ;;
    zb_v|dualpipev)   echo "--num-layers-per-virtual-pipeline-stage $((NLAYERS / (PP * 2)))" ;;
    *) echo "unknown policy $1" >&2; exit 2 ;;
  esac
}

for pol in $POLICIES; do
  d="$OUT/C_$pol"
  mkdir -p "$d"
  echo "=================================================================="
  echo "  $pol   L=$NLAYERS  M=$M  ->  $d"
  echo "=================================================================="
  # shellcheck disable=SC2046
  CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 \
  PIPELINE_SCHEDULE="$pol" \
  torchrun --nproc_per_node=$PP pretrain_gpt.py \
    "${MODEL[@]}" "${TRAIN[@]}" "${WGRAD[@]}" $(vp_flag "$pol") --save "$d/ckpt" \
    2>&1 | tee "$OUT/C_$pol.txt"
  rc=${PIPESTATUS[0]}
  echo "[$pol] exit=$rc"
  # M < 2*PP is the guard's NEGATIVE CONTROL, not a failure. Reporting an
  # expected refusal as "FAILED" is the same mislabelling that made a verifier
  # defect look like a layout defect earlier: it sends you to debug working code.
  if [ "$M" -lt $((PP * 2)) ] && [ "$pol" = "dualpipev" ]; then
    if [ "$rc" -ne 0 ] && grep -q "DualPipeV requires M >= 2\*PP" "$OUT/C_$pol.txt"; then
      echo "[$pol] NEGATIVE CONTROL PASSED: the guard refused M=$M."
      echo "        Check above that the zb_v leg COMPLETED at M=$M -- that is"
      echo "        what shows the restriction is policy-specific, not a blanket"
      echo "        one, which matters because zb_v / v_min / v_half / bitpipe all"
      echo "        keep running the M=4 column in the sweep."
      exit 0
    fi
    echo "[$pol] NEGATIVE CONTROL FAILED: M=$M is below 2*PP but the run did not"
    echo "        stop on the guard (exit=$rc). The schedule for M < 2*PP is not"
    echo "        merely slower, it is undefined -- step_4 goes negative and the"
    echo "        F count silently stops equalling M."
    exit 1
  fi
  # Did --load actually take? A run that silently fell back to random init makes
  # every comparison below a comparison of two random initialisations.
  if grep -qiE "will not load any checkpoints|could not find the metadata|start from random" \
          "$OUT/C_$pol.txt"; then
    echo "[$pol] FATAL: the checkpoint did NOT load -- this run initialised"
    echo "        randomly. Weights are then a function of the chunk SHAPES, so"
    echo "        zb_v and dualpipev would still agree bit-for-bit while 1f1b"
    echo "        diverges (cos ~ 0, ratio ~ 1). Fix CKPT and rerun ALL legs."
    grep -iE "will not load|could not find the metadata|start from random" \
         "$OUT/C_$pol.txt" | head -3
    exit 1
  fi
  if ! grep -qiE "successfully loaded checkpoint|loading checkpoint from|loaded checkpoint" \
            "$OUT/C_$pol.txt"; then
    echo "[$pol] WARNING: no checkpoint-load line found in the log. The grep"
    echo "        patterns may not match this megatron version -- confirm by hand"
    echo "        before trusting the comparison."
  fi
  if [ "$rc" -ne 0 ]; then
    echo "[$pol] FAILED -- stop here. A missing leg makes every comparison below"
    echo "        meaningless, and 'no output' reads the same as 'passed'."
    exit 1
  fi
done

echo
echo "=================================================================="
echo "  COMPARE"
echo "=================================================================="
# PRIMARY: dualpipev vs zb_v. Identical layout (verified per (rank, chunk) at
# L=16/32), single replica, per-chunk wgrad accumulated in ascending microbatch
# order -- so BIT-IDENTICAL is the expectation, not 1~2 ulp. rtol 0.
if [[ "$POLICIES" == *zb_v* && "$POLICIES" == *dualpipev* ]]; then
  echo "--- dualpipev vs zb_v   (rtol 0: bit-identical expected) ---"
  python3 layer_wgrad_compare.py \
    --a "$OUT/C_zb_v"      --map-a vshape    --vp-a 2 \
    --b "$OUT/C_dualpipev" --map-b dualpipev --vp-b 2 \
    --iter 1 --pp "$PP" --nlayers "$NLAYERS" --rtol 0
fi

# SECONDARY: dualpipev vs 1f1b. Different LAYOUT, same weights (both --load the
# same checkpoint), so this additionally exercises the layer-index mapping
# end-to-end -- something the zb_v leg cannot see, because zb_v and dualpipev
# share the mapping. Chimera/BitPipe could not do this leg; DualPipeV can.
if [[ "$POLICIES" == *1f1b* && "$POLICIES" == *dualpipev* ]]; then
  echo
  echo "--- dualpipev vs 1f1b   (different layout, same weights) ---"
  python3 layer_wgrad_compare.py \
    --a "$OUT/C_1f1b"      --map-a staircase --vp-a 1 \
    --b "$OUT/C_dualpipev" --map-b dualpipev --vp-b 2 \
    --iter 1 --pp "$PP" --nlayers "$NLAYERS" --rtol 0
fi

cat <<'NOTE'

------------------------------------------------------------------
READING THE OUTPUT

  expected:  OK=<all>  DIFF=0   cos median=+1.000   |b|/|a| median=1.000
             RESULT: PASS
             and NO duplicate keys reported for dualpipev.

  dups: chimera/bitpipe EXPECT duplicates (two replicas) and their agreement is
        the evidence that the replica all-reduce ran. DualPipeV is coverage x1,
        so any duplicate is a BROKEN layout. Stop if you see one.

  rel != 0: do NOT reach for the "fp32 reassociation" explanation used for
        chimera (1.3e-7~1.8e-7) and bitpipe (2.2e-7). Those split a stage's
        gradient across two devices and re-sum it; DualPipeV does not. Suspect,
        in order: (1) per-chunk wgrad pop order, (2) the microbatch stream,
        (3) dropout actually being 0 in BOTH legs -- grep the logs.

  cos ~ +0.994 with rel ~ 3.3e-1 is the dropout-on signature (measured control).
  cos ~ 0 with |b|/|a| ~ 1 is DIFFERENT WEIGHTS: --load did not take. OBSERVED at
        L=16 -- and note what it looked like: the dualpipev-vs-zb_v leg still
        reported bit-identical PASS, because those two share chunk shapes and
        therefore draw the SAME random weights. The 1f1b leg is the only thing
        that can see it. That is what the second leg is for; do not drop it.

  L=8 puts ONE layer in each chunk, which hides layer-offset UNIT errors. Rerun
  with NLAYERS=16 (and a matching checkpoint) before believing a PASS.
------------------------------------------------------------------
NOTE