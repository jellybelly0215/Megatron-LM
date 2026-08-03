# Copyright (c) 2025. DualPipeV schedule generation.
#
# DualPipeV: the "cut-in-half" V-shape reduction of DualPipe.
#
# ============================================================================
# PROVENANCE -- READ THIS FIRST, IT CHANGES HOW THIS FILE MUST BE VERIFIED
# ============================================================================
# DualPipe itself is from the DeepSeek-V3 Technical Report (arXiv 2412.19437)
# Sec 3.2.1, but the report contains NO schedule: Fig 5 is a picture and the
# prose describes the overlap idea. DualPipeV is not in that report and has no
# paper at all. It was introduced by Sea AI Lab (= sail-sg, the zero-bubble
# authors whose WeightGradStore we already ported) as "Cut-in-half" in a blog
# post, and is credited as such in the deepseek-ai/DualPipe README:
#
#   "DualPipeV is a concise V-shape schedule derived from DualPipe using a
#    'cut-in-half' procedure, introduced by Sea AI Lab as 'Cut-in-half' in
#    their blog post. Thanks to them for this efficient schedule!"
#
#   blog: https://hackmd.io/@ufotalent/r1lVXsa9Jg
#   ref impl: deepseek-ai/DualPipe, dualpipe/dualpipev.py  (step())
#
# CONSEQUENCE FOR VERIFICATION. For chimera / bitpipe we DERIVED a closed form
# from the paper and used the reference implementation as an independent
# after-the-fact control -- two witnesses. Here the reference implementation is
# the ONLY definition, so transcription IS the implementation and comparing
# against the reference proves nothing about the transcription. The three
# substitutes, in order of strength:
#
#   1. wgrad vs ZB-V at --rtol 0 (BIT-IDENTICAL, not 1~2 ulp). DualPipeV is a
#      SINGLE replica, so unlike chimera/bitpipe there is no cross-device
#      re-summation of a stage gradient and fp32 reassociation cannot happen.
#      The per-chunk wgrad accumulation order is ascending microbatch (asserted
#      in build_dualpipev_order below), which is ZB-V's order. This gate is
#      completely independent of the reference.
#   2. re-derive the README's bubble / activation formulas from the emitted
#      order (verify_dualpipev.py). Already found one discrepancy: the README
#      says activation = PP+1 and our count agrees, while DeepSeek-V3 Table 2
#      says 2*PP+1. Memory decides OOM here, so document the disagreement.
#   3. negative controls: perturb one of the eight step counts by +-1 and
#      confirm the verifier actually catches it.
#
# ============================================================================
# WHY A SEPARATE FILE (not zbv_schedule.py, not dualpipe_schedule.py)
# ============================================================================
# The LAYOUT is byte-for-byte ZB-V's: one model replica, 2*PP stages in a V,
# 2 chunks per device, chunk = L/(2*PP) layers, weights = 1*Mtheta. Everything
# outside this file is therefore REUSED UNCHANGED -- the seven model-placement
# switches, logical_position._zbv_first/_zbv_last, the four direction-split PGs
# (_zbv_dir_groups), and the V-shape executor. That is the whole reason to do
# DualPipeV before DualPipe.
#
# What is new is only the ORDER, and it is not expressible as an offset table
# like build_vshape_order's: it is an eight-phase per-rank state machine. Adding
# it as a `variant` inside build_vshape_order would put a second, structurally
# different generator behind the same _base_times/_fill_w machinery and put
# v_min / v_half measurements at risk. Those must stay reproducible (hard
# constraint), so: separate file, zero edits to zbv_schedule.py.
#
# It is also NOT dualpipe_schedule.py. DualPipe proper is 2 replicas x PP
# straight stages (chimera's topology, 2*Mtheta, pair allreduce), which needs
# the replica machinery this file does not touch at all. Sharing a file would
# couple a 1-replica policy to a 2-replica one.
#
# ============================================================================
# TOPOLOGY (p = PP devices, 2p stages; identical to ZB-V / v_min / v_half)
# ============================================================================
#   chunk 0 -> stage r        forward flows r -> r+1
#   chunk 1 -> stage 2p-1-r   forward flows r -> r-1
#
#   rank 0    : embedding (chunk0, stage 0) AND loss (chunk1, stage 2p-1)
#   rank p-1  : the V vertex -- chunk0's F output feeds chunk1's F input locally,
#               and chunk1's B output feeds chunk0's B input locally
#
# ONE microbatch traverses chunk0 across all ranks and then chunk1 back, so both
# chunks see the SAME microbatch ids 0..m-1. (Contrast chimera/bitpipe, where the
# two chunks belong to different replicas and the id sets are disjoint.)
#
# ============================================================================
# THE SCHEDULE -- eight phases, transcribed from dualpipev.py step()
# ============================================================================
#   Step 1: nF0                 (p - r - 1) * 2
#   Step 2: nF0F1               r + 1
#   Step 3: nB1W1F1   (ZB)      p - r - 1
#   Step 4: nF0B1F1B0 (main)    m - 2p + r + 1
#   Step 5: nB1F1B0             p - r - 1
#   Step 6: nB1B0     (ZB tail) r + 1
#   Step 7: nWB0      (ZB)      p - r - 1
#   Step 8: nW                  r + 1
#
# Step 4 is where the paper's F&B overlap lives; see the DEVIATIONS block.
# The reference's `is_last_rank` special case at Step 4 i==0 and the send/recv
# suppression flags throughout Step 2 are COMMUNICATION-only: the compute order
# it produces is F0 then B1, identical to the general branch. Verified by
# transcription; do not reintroduce those branches here, comm placement is the
# ZB passes' job.
#
# MEASURED (verify_dualpipev.py, p in {4,6,8}, m in {2p..8p}):
#   idle         = p-1 per device, UNIFORM across devices and INDEPENDENT of m
#                  (weighted ASAP sim, cost F = B_dgrad = W = 1, so a full
#                  backward costs 2 and one microbatch costs 6 per device;
#                  idle = span - 6m)
#   peak         = 2p+1 chunk-activations  == README's "PP+1" with PP=2p stages
#                  (v_min / v_half sit at 2p, so DualPipeV is ONE activation
#                  worse -- max_mem=[2p] would be wrong here, see GraphConfig)
#   weights      = 1*Mtheta                == ZB-V family
#   cross p2p    = 4(p-1) messages per microbatch: 2p-1 forward hops of which
#                  exactly ONE is local (the V vertex), x2 for backward. Same as
#                  the ZB-V family and 2x 1F1B, as it must be -- the layout is
#                  identical, only the order differs.
#   deferred W   = 2p - r - 1 on device r: 2(p-r-1) from Steps 3/7 plus r+1 from
#                  Step 8. NOT uniform across devices, and NOT every B is split.
#
# CORROBORATED BY THE PRIMARY SOURCE (Sea AI Lab blog, 27 Feb 2025,
# "DualPipe could be better without the Dual", Qi / Wan / Huang / Lin).
#
# The blog is the schedule's origin and is INDEPENDENT of the reference code, so
# it supplies the second witness the PROVENANCE block above says we lack. Three
# separate confirmations:
#
#  (a) LAYOUT. Blog Fig 2 maps 4 devices to model layers {0,7} {1,6} {2,5} {3,4}
#      -- exactly stage_of(): chunk0 -> r, chunk1 -> 2p-1-r.
#
#  (b) FIG 3 CELL-FOR-CELL. Blog Fig 3 is the Cut-in-half schedule at 4 devices,
#      M=10. Extracting its F / B / W cells per device row and diffing against
#      this generator (fused form: an immediate W folded back into its B) gives
#      47 / 46 / 45 / 44 cells and an EXACT match on all four rows, including
#      F=20, B=20, W=[7,6,5,4] per device. That also confirms the corrected
#      deferred-W count 2p-r-1 from a source outside this codebase.
#      LIMIT: the figure encodes first-half vs second-half layers by where the
#      microbatch digit sits inside the cell, which did not survive raster
#      extraction. The diff covers the TYPE sequence, not the chunk assignment.
#
#  (c) TABLE 1, all four columns, D = number of devices AFTER cutting:
#          bubble ((D-1)/2)(F&B + B - 3W) | parameter 1x | activation +1/2
#          | PP communication 2x
#      parameter, activation and PP communication all match what this file and
#      verify_dualpipev.py measure: 1*Mtheta; peak 2p+1 half-stage chunks
#      = (p + 1/2) full-stage units = D + 1/2; and 4(p-1) messages per
#      microbatch = 2x 1F1B.
#
# BUBBLE: RESOLVED, AND THE DualPipe README IS WRONG.
#   Blog:   ((D-1)/2)(F&B + B - 3W),  D = devices = p        -> (p-1)/2 units
#   README: (PP/2 - 1)(F&B + B - 3W), PP = stages = 2p       -> (p-1)   units
#   The two agree on the DualPipe row (there #Devices == PP), so the F&B
#   convention is shared and the DualPipeV row differs by a clean factor of 2.
#   The README appears to have reused DualPipe's expression while changing
#   #Devices. At the ZB literature's canonical ratio F : B_dgrad : W = 1 : 1 : 1
#   (so B_full = 2F, W = F) and F&B := F + B_full for the no-overlap case, the
#   blog's form gives ((p-1)/2)(3 + 2 - 3) = p-1 -- EXACTLY the per-device idle
#   measured here for p in {4, 6, 8}. The blog agrees with us; the README is 2x.
#
# BUT THE FORMULA IS ONLY VALID AT THAT COST RATIO. Sweeping the cost vector,
# measured idle fits A(p-1) + B with A and B that the formula does not track:
#       (cf, cb, cw)      formula   measured
#       (1,   1,   1)     p-1       p-1          <- agrees
#       (1,   2,   1)     3(p-1)/1  3(p-1) - 1
#       (1, 1.5, 0.5)     1.75(p-1) 2.5(p-1) - 1
#       (1,   3,   1)     3(p-1)    5(p-1) - 1
#   The slope in cb even depends on cw, so the critical path RECOMPOSES with the
#   cost ratio -- as a real schedule's would. The closed form is therefore a
#   statement at the canonical ratio, not an identity. Do not use it to predict
#   this box, where B_full / F is a measured quantity: quote the ASAP idle with
#   its cost model stated, and treat the p-1 agreement as a verification point
#   (which is what verify_dualpipev.py asserts) rather than a model.
#
# M >= 2p: RESOLVED, AND IT IS NOT THE REFERENCE BEING CONSERVATIVE.
#   Neither the blog nor Qi et al., "Pipeline Parallelism with Controllable
#   Memory" (arXiv 2405.15362) states a microbatch bound -- the blog's Fig 3 uses
#   M = 10 and the paper's Fig 4 uses M = 2d -- so it had to be derived from the
#   phase machine and then measured. Two distinct bounds:
#
#   (i) CONSTRUCTIBILITY. F0 emissions = step_1 + step_2 + step_4
#         = 2(p-r-1) + (r+1) + (M - 2p + r + 1) = M   for any r, algebraically.
#       But range() of a negative is zero iterations, so the identity holds only
#       while step_4 >= 0, i.e. M >= 2p - 1 (binding at r = 0). Measured: p in
#       {4,6}, every M from p to 2p+1 -- constructible exactly from 2p-1 up.
#
#   (ii) BALANCED MEMORY, which is the real bound. At M = 2p-1 the schedule
#        builds and passes every structural check, but the peak becomes NON-
#        UNIFORM across devices: [8, 9] at p=4 instead of [9, 9]. Balanced peak
#        memory is the entire point of the V-Shape family (Controllable Memory
#        Sec 3.1: the constraints d0_F = d1_B, d1_F = d0_B exist for it), so a
#        schedule that breaks it is not the schedule. verify_dualpipev.py's
#        chk_blog_table1 is what catches this, and it is the only check that can.
#
#   So the reference's `num_chunks >= num_ranks * 2` is EXACTLY TIGHT at the
#   balanced-memory boundary, not padding. And our M=4 column is hopeless under
#   either bound: at p=4, M=4 gives step_4 = -3. The 40 lost cells are a property
#   of the schedule, not of this implementation -- note that v_min / v_half DO run
#   at M=4, so this is specific to DualPipeV's eight-phase warmup.
#
# ============================================================================
# THE RESEARCH CLAIM THE BLOG MAKES, WHICH IS WHY THIS POLICY IS WORTH MEASURING
# ============================================================================
# Section title: "Cut-in-half is an EP specialized ZB-V Schedule". The blog then
# shows that untying F/B and squeezing, then untying B/W in the cooldown, turns
# Cut-in-half INTO ZB-V and achieves zero bubble -- i.e. DualPipeV's bubbles
# exist only to serve the F&B overlap that Expert Parallelism needs.
#
# Our box has no EP (dense GPT, TP=1, EP=1, DP=1) and no F&B overlap. So the
# authors' own analysis is an a-priori prediction we can falsify:
#
#   zb_v / v_min / v_half should BEAT dualpipev on every cell where both fit.
#
# It is sharper than that, because the two dominate on BOTH axes at once.
# Controllable Memory Table 1 gives V-ZB peak = M (the whole model's activation,
# = 2p chunks here) with bubbles 0, while DualPipeV is 2p+1 chunks with idle
# p-1 > 0. So against zb_v specifically, dualpipev is strictly worse in memory
# (by exactly one chunk) AND strictly worse in bubble -- there is no axis left on
# which it could win. v_min (~M/3) and v_half (~M/2) are further ahead on memory
# still, so they should also cover more cells before OOM.
#
# That makes dualpipev vs zb_v a clean isolation of the cost of the EP
# specialization on hardware where EP is absent -- an axis Chimera vs BitPipe
# could not provide. A strict win for dualpipev here would contradict two
# independent primary sources and would need explaining, not celebrating; the
# first thing to suspect would be the schedule-generation cost that lru_cache is
# there to remove.
#
# ============================================================================
# DELIBERATE DEVIATIONS FROM THE REFERENCE (document these in the writeup)
# ============================================================================
# 1. NO F&B OVERLAP. Step 4's `_forward_backward_chunk` calls the module type's
#    `overlapped_forward_backward` static method when it exists and otherwise
#    falls back to plain sequential F-then-B. The fused version interleaves
#    attention / all-to-all dispatch / MLP / all-to-all combine and hand-splits
#    SMs between comm and compute; with a dense GPT at TP=1 / EP=1 / DP=1 there
#    is no all-to-all to hide, so we port the fallback. It is the reference's
#    own path, not a workaround -- but it means the headline claim of the paper
#    is NOT under test here, and the bubble becomes (p-1)(F + 2B - 3W) rather
#    than (p-1)(F&B + B - 3W).
#
# 2. EVERY BACKWARD IS SPLIT (fuse_bw=False, the default). The reference splits
#    only Steps 3/6/7 and runs a fused full backward elsewhere. A full backward
#    would have to be emitted as FuncType.BW, and then a single microbatch's
#    backward chain is BW on some stages and B on others -- but NodeKey carries
#    the type, so get_prev_key()'s B(lgi) <- B(lgi+1) lookup fails with
#    "Cannot find prev node" inside add_send_recv_peer_stage. Rather than patch
#    the shared ZB passes on day one, we emit B + W everywhere and place the W
#    immediately after its B wherever the reference did not defer it.
#
#    This is cost-neutral in the ASAP model and that has been CHECKED, not
#    assumed: a weighted ASAP simulation over both variants (immediate W merged
#    into its B as one node of duration cost_b + cost_w, vs. two nodes) gives
#    byte-identical span AND per-device idle for p in {4,6,8} x m in {2p, 4p},
#    under F=B=W=1 and under F=1/B=1.5/W=0.5. Total work per device is the same
#    either way and the W does not move, so only node granularity differs.
#    It is also what ZB-H1 already does on every backward, so the code path is
#    exercised. Two real differences to be honest about: the wgrad GEMM loses
#    fusion, and SEND_BACKWARD now goes out between B and W instead of after
#    both -- which is the ZB benefit, so this deviation is not sign-neutral even
#    though the model says it is.
#
#    fuse_bw=True emits BW and is the ablation that measures exactly this. It
#    requires ScheduledNode.get_key() to normalise BW -> B; the capability is
#    probed at build time so the failure is a clear assert instead of the
#    confusing ValueError above.
#
# 3. SWEEP COVERAGE. The reference asserts num_chunks >= num_ranks * 2, i.e.
#    m >= 2p = 8 at PP=4. Note this contradicts the DeepSeek-V3 report's claim
#    that DualPipe "only requires that the pipeline stages and micro-batches be
#    divisible by 2". Under our BATCH grid that removes the entire M=4 column:
#    40 of the V-shape family's 120 cells (33%), and with it the ONLY mbs=16
#    cell -- so the large-message end of the activation axis is not covered.
#    Unlike DualPipe, m need NOT be even.
#
# ============================================================================
# LAYER-GROUP CONVENTION
# ============================================================================
#   layer_group_idx = global stage = r (chunk0) / 2p-1-r (chunk1)
#   GraphConfig(max_chunks=2)  =>  num_layer_groups() == 2p
# This is create_schedule()'s and build_vshape_order()'s existing convention,
# copied verbatim so that the comm passes see exactly what they see for ZB-V.
# Do not "simplify" it to the local chunk index: get_prev_key() walks lgi +- 1
# and would wire stage r to stage r+1 of the wrong chunk at the V vertex.

import functools
import os as _os
from typing import Dict, List, Tuple

# megatron is imported LAZILY, inside the functions that build ScheduledNodes.
# Reason: dualpipev_action_order() below is the single source of truth for the
# schedule, and verify_dualpipev.py must be able to import it with no torch and
# no megatron on the path. If these were module-level imports the verifier would
# either need megatron (slow, and unavailable when iterating on a laptop) or
# would have to reimplement the eight-phase machine -- and a verifier holding its
# own copy of the schedule is the zb_h2 / zb_h2_exec failure mode: it validates
# something the executor does not run.
#
# Cost is nil: the lazy imports sit behind lru_cache, so they run once per (p, m).

__all__ = [
    "C_DOWN",
    "C_UP",
    "N_CHUNKS",
    "stage_of",
    "wire_pred",
    "dualpipev_step_counts",
    "dualpipev_action_order",
    "deferred_backwards",
    "build_dualpipev_order",
    "build_dualpipev_schedule",
]

# Local model-chunk indices == vp_stage values. model[0] is built first in
# training.get_model(), so this order also fixes RNG consumption -- which is what
# makes the bit-identical wgrad comparison against ZB-V legitimate.
C_DOWN, C_UP = 0, 1
N_CHUNKS = 2

# VERIFICATION ONLY. verify_dualpipev.py flips these to make its NEGATIVE
# controls test the VERIFIER rather than the generator's own _selfcheck. Left on
# / off as shipped, they are inert. Never set from the executor path: a False
# _SELFCHECK removes the guard that catches a bad (p, m) at build time, and
# _STEP6_PARITY_FLIP emits a schedule that differs from the reference in WHICH
# backwards defer their wgrad -- no count changes, so nothing downstream notices.
_SELFCHECK = True
_STEP6_PARITY_FLIP = False


# ---------------------------------------------------------------------------
# geometry -- single source of truth, same formulas as the ZB-V family
# ---------------------------------------------------------------------------
def stage_of(p: int, r: int, chunk: int) -> int:
    """Global stage id (0..2p-1) of local `chunk` on device `r`. Also the lgi."""
    assert 0 <= chunk < N_CHUNKS, chunk
    return r if chunk == C_DOWN else 2 * p - 1 - r


def wire_pred(chunk: int, fwd: bool) -> bool:
    """True -> chain flows low->high rank (send next, recv prev); False -> reverse.

    Identical to schedules._zbv_pred, restated here only so a reader of this file
    can see that the four direction-split PGs are unchanged. Do NOT add a fifth
    PG table: chunk0-F / chunk1-B share the r->r+1 wire exactly as in ZB-V.
    """
    assert 0 <= chunk < N_CHUNKS, chunk
    return (chunk == C_DOWN) == fwd


def _validate(p: int, m: int):
    assert p >= 2, f"DualPipeV needs at least 2 devices, got PP={p}"
    assert m >= 2 * p, (
        f"DualPipeV needs num_microbatches >= 2*PP (got M={m}, PP={p}). This is "
        f"the reference's `num_chunks >= num_ranks * 2` assert: below it, "
        f"step_4 = M - 2*PP + r + 1 goes negative on the low ranks and the "
        f"steady-state phase does not exist. Note the DeepSeek-V3 report claims "
        f"only divisibility by 2 is required; the reference disagrees."
    )
    if p == 2:
        # Same caveat as chimera/bitpipe: at PP=2 rank0 and rank1 are both
        # 'prev' and 'next' of each other and add_send_recv_peer_stage cannot
        # tell a ring wraparound from a neighbour hop. PP=2 is also degenerate.
        raise AssertionError(
            "DualPipeV generator is not validated at PP=2 (ring-wraparound "
            "ambiguity in the ZB comm pass). Our sweep runs PP=4."
        )


# ---------------------------------------------------------------------------
# the eight phases
# ---------------------------------------------------------------------------
def dualpipev_step_counts(p: int, r: int, m: int) -> Dict[str, int]:
    """The eight step counts on device r. Exposed so verify_dualpipev.py can
    perturb exactly one of them (negative control) without editing this file, and
    so the transcription can be diffed against dualpipev.py line by line."""
    return {
        "step_1": (p - r - 1) * 2,
        "step_2": r + 1,
        "step_3": p - r - 1,
        "step_4": m - 2 * p + r + 1,
        "step_5": p - r - 1,
        "step_6": r + 1,
        "step_7": p - r - 1,
        "step_8": r + 1,
    }


def dualpipev_action_order(
    p: int, m: int, _step_deltas: Dict[str, int] = None
) -> Dict[int, List[Tuple[str, int, int, bool]]]:
    """SINGLE SOURCE OF TRUTH: {device: [(kind, chunk, microbatch, deferred)]}.

    kind in {'F', 'B', 'W'}. `deferred` is True on a B whose wgrad the reference
    postpones (Steps 3/6/7) and on the W that consumes it; False on a B the
    reference would have run as one fused full backward.

    Pure python, no torch, no megatron -- verify_dualpipev.py imports THIS and
    nothing else, so the verifier cannot accidentally validate a different
    schedule than the one the executor runs (the zb_h2 / zb_h2_exec failure
    mode). build_dualpipev_order() is a thin ScheduledNode wrapper over it.

    _step_deltas: VERIFICATION ONLY. {'step_3': +1} shifts that one step count,
    to check that verify_dualpipev.py's suite actually catches an off-by-one
    instead of silently accepting it. build_dualpipev_order() never forwards it,
    so a perturbed order cannot reach the executor. An off-by-one in Step 6 in
    particular changes only WHICH backwards defer their wgrad, so it does not
    crash -- it moves wgrad GEMMs around and shifts median_ms. That is precisely
    the class of defect a negative control has to be able to see.
    """
    _validate(p, m)
    d = dict(_step_deltas or {})
    unknown = set(d) - {f"step_{i}" for i in range(1, 9)}
    assert not unknown, f"unknown step name(s) in _step_deltas: {sorted(unknown)}"
    out: Dict[int, List[Tuple[str, int, int, bool]]] = {}

    for r in range(p):
        acts: List[Tuple[str, int, int, bool]] = []
        fid = [0, 0]          # next F microbatch per chunk
        bid = [0, 0]          # next B microbatch per chunk
        wq: List[Tuple[int, int]] = []   # FIFO of (chunk, mb) awaiting a W

        def A(kind: str, chunk: int, zb: bool = False):
            if kind == "F":
                mb = fid[chunk]
                fid[chunk] += 1
            else:
                mb = bid[chunk]
                bid[chunk] += 1
            acts.append((kind, chunk, mb, zb))
            if kind == "B":
                # Deferred wgrad joins the reference's global FIFO; a non-deferred
                # backward gets its W right here so that every B has exactly one
                # W (see DEVIATIONS 2).
                if zb:
                    wq.append((chunk, mb))
                else:
                    acts.append(("W", chunk, mb, False))

        def Wpop():
            assert wq, (
                f"DualPipeV rank{r}: Step W with an empty deferred queue at "
                f"action {len(acts)}. A step count is wrong -- the emitted "
                f"W total must equal the emitted deferred-B total."
            )
            chunk, mb = wq.pop(0)          # reference: single global FIFO
            acts.append(("W", chunk, mb, True))

        # Step 1: nF0
        for _ in range((p - r - 1) * 2 + d.get("step_1", 0)):
            A("F", C_DOWN)

        # Step 2: nF0F1
        for _ in range(r + 1 + d.get("step_2", 0)):
            A("F", C_DOWN)
            A("F", C_UP)

        # Step 3: nB1W1F1  (zero bubble)
        for _ in range(p - r - 1 + d.get("step_3", 0)):
            A("B", C_UP, zb=True)
            Wpop()
            A("F", C_UP)

        # Step 4 (main): nF0B1F1B0
        # The reference's is_last_rank branch at i == 0 differs only in which
        # sends are suppressed; its compute order is F0 then B1, same as here.
        step_4 = m - 2 * p + r + 1 + d.get("step_4", 0)
        assert step_4 >= 1, (
            f"step_4={step_4} on rank {r}; _validate is wrong (or _step_deltas "
            f"pushed it below 1, which is a legitimate negative-control catch)")
        for _ in range(step_4):
            A("F", C_DOWN)
            A("B", C_UP)
            A("F", C_UP)
            A("B", C_DOWN)

        # Step 5: nB1F1B0
        for _ in range(p - r - 1 + d.get("step_5", 0)):
            A("B", C_UP)
            A("F", C_UP)
            A("B", C_DOWN)

        # Step 6: nB1B0  (the second half of the chunks use zero bubble)
        # The zb flag flips in the MIDDLE of the loop, and which of B1 / B0 it
        # catches first depends on r's parity. Transcribe exactly; an off-by-one
        # here changes only the W count, so it will not crash -- it will silently
        # move wgrad GEMMs across the schedule and shift median_ms.
        step_6 = r + 1 + d.get("step_6", 0)
        parity = (r + 1) % 2 if _STEP6_PARITY_FLIP else r % 2
        zb = False
        for i in range(step_6):
            if i == step_6 // 2 and parity == 1:
                zb = True
            A("B", C_UP, zb=zb)
            if i == step_6 // 2 and parity == 0:
                zb = True
            A("B", C_DOWN, zb=zb)

        # Step 7: nWB0  (zero bubble)
        for _ in range(p - r - 1 + d.get("step_7", 0)):
            Wpop()
            A("B", C_DOWN, zb=True)

        # Step 8: nW
        for _ in range(r + 1 + d.get("step_8", 0)):
            Wpop()

        assert not wq, (
            f"DualPipeV rank{r}: {len(wq)} deferred wgrad(s) never popped "
            f"({wq}). The reference asserts the same thing "
            f"(`WeightGradStore.funcs_queue.empty()`); reaching iteration end "
            f"in this state means WeightGradStore.assert_empty() would fire."
        )
        out[r] = acts

    if _SELFCHECK:
        _selfcheck(p, m, out)
    return out


def deferred_backwards(p: int, m: int, r: int):
    """Closed form for {(chunk, mb) whose wgrad device r defers}.

    Re-DERIVED from the eight step counts, not read off the emission loop, so it
    is an independent statement about the schedule rather than a restatement of
    the code. verify_dualpipev.py compares the two.

    This is the only invariant that pins WHICH backwards defer. Every count-based
    check is blind to it: moving the Step 6 zb boundary by one keeps all F/B/W
    totals and all per-chunk orderings intact, so it does not crash and it does
    not change the gradient -- it only moves wgrad GEMMs across the timeline and
    shifts median_ms. That is the defect class this function exists to catch.
    """
    s3 = s5 = s7 = p - r - 1
    s4 = m - 2 * p + r + 1
    s6 = r + 1
    out = set()
    # Step 3: the first s3 chunk1 backwards.
    out |= {(C_UP, j) for j in range(s3)}
    # Step 6 runs after s3 + s4 + s5 chunk1 backwards and s4 + s5 chunk0 ones.
    b1_base = s3 + s4 + s5
    b0_base = s4 + s5
    half = s6 // 2
    # zb turns on before the chunk1 B at i == half when r is odd, and after it
    # (so before the chunk0 B) when r is even.
    out |= {(C_UP, b1_base + i) for i in range(s6)
            if i > half or (i == half and r % 2 == 1)}
    out |= {(C_DOWN, b0_base + i) for i in range(s6) if i >= half}
    # Step 7: the last s7 chunk0 backwards.
    out |= {(C_DOWN, m - 1 - j) for j in range(s7)}
    return out


def _selfcheck(p, m, order):
    """Structural invariants that must hold before any ScheduledNode is built.

    These are cheap and they run inside the lru_cache'd path (once per (p, m)),
    so they cost nothing per iteration. They exist because every one of them has
    a silent failure mode: wrong counts corrupt the gradient without crashing,
    and a non-ascending W order breaks the bit-identity gate against ZB-V while
    still producing a plausible loss curve.
    """
    for r, acts in order.items():
        for chunk in (C_DOWN, C_UP):
            for kind in ("F", "B", "W"):
                mbs = [a[2] for a in acts if a[0] == kind and a[1] == chunk]
                assert len(mbs) == m, (
                    f"rank{r} chunk{chunk}: {len(mbs)} {kind} nodes, expected {m}"
                )
                assert mbs == sorted(mbs), (
                    f"rank{r} chunk{chunk}: {kind} order is not ascending in "
                    f"microbatch: {mbs}. For W this breaks the --rtol 0 gate "
                    f"against ZB-V, because zbpp_utils.WeightGradStore pops a "
                    f"per-chunk FIFO and the wgrad accumulation order into "
                    f"main_grad would then differ from ZB-V's."
                )
                assert len(
                    set(mbs)) == m, f"rank{r} chunk{chunk}: duplicate {kind}"
        # F -> B -> W ordering per (chunk, mb) on this device
        pos = {}
        for i, (kind, chunk, mb, _z) in enumerate(acts):
            pos[(kind, chunk, mb)] = i
        for chunk in (C_DOWN, C_UP):
            for mb in range(m):
                assert (pos[("F", chunk, mb)]
                        < pos[("B", chunk, mb)]
                        < pos[("W", chunk, mb)]), (
                    f"rank{r} chunk{chunk} mb{mb}: F/B/W out of order"
                )


# ---------------------------------------------------------------------------
# ScheduledNode emission
# ---------------------------------------------------------------------------
def _zbv():
    """Lazy handle on zbv_schedule (see the import note at the top)."""
    from megatron.core.pipeline_parallel import zbv_schedule as z
    return z


def _bw_key_is_normalised() -> bool:
    """Does ScheduledNode.get_key() map BW onto B?

    Needed only for fuse_bw=True. Probed rather than assumed because the answer
    lives in the shared zbv_schedule.py: if a future edit adds the
    normalisation, fuse_bw starts working with no change here; if it is absent,
    we want a readable assert instead of ValueError('Cannot find prev node').
    """
    z = _zbv()
    probe = z.ScheduledNode(type=z.BW, stage=0, microbatch=0, chunk=0,
                            layer_group_idx=0, seq_split_idx=0)
    return probe.get_key() == z.NodeKey(z.B, 0, 0, 0)


def build_dualpipev_order(p: int, m: int, fuse_bw: bool = False) -> List[list]:
    """Compute-only per-device execution order (F / B / W, or F / BW / B / W).

    Feed to run_schedule_passes(...) to get SEND/RECV nodes and ASAP times.
    """
    if fuse_bw:
        assert _bw_key_is_normalised(), (
            "fuse_bw=True needs ScheduledNode.get_key() to return NodeKey(B, ...) "
            "for FuncType.BW. Without it a microbatch's backward chain mixes B "
            "and BW nodes and add_send_recv_peer_stage cannot resolve "
            "get_prev_key(). See DEVIATIONS 2 in this file's header. Unset "
            "DUALPIPEV_FUSE_BW to use the default all-split order."
        )

    z = _zbv()
    # _step_deltas is deliberately NOT forwarded: a perturbed order is a
    # verification artefact and must never be reachable from the executor.
    order = dualpipev_action_order(p, m)
    local_order: List[List["z.ScheduledNode"]] = [[] for _ in range(p)]

    for r in range(p):
        # A non-deferred B is immediately followed by its own W; when fusing we
        # drop that W and promote the B to BW. Look one action ahead rather than
        # rebuilding the sequence, so there is still exactly one generator.
        acts = order[r]
        skip = set()
        for i, (kind, chunk, mb, deferred) in enumerate(acts):
            if i in skip:
                continue
            if fuse_bw and kind == "B" and not deferred:
                nxt = acts[i + 1]
                assert nxt == ("W", chunk, mb, False), (
                    f"rank{r}: expected the immediate W of B(c{chunk},mb{mb}) at "
                    f"index {i+1}, found {nxt}"
                )
                skip.add(i + 1)
                typ = z.BW
            else:
                typ = {"F": z.F, "B": z.B, "W": z.W}[kind]
            local_order[r].append(
                z.ScheduledNode(
                    type=typ,
                    stage=r,                                  # physical device
                    microbatch=mb,
                    chunk=chunk,                              # 0 = down, 1 = up
                    layer_group_idx=stage_of(p, r, chunk),    # global stage
                    seq_split_idx=0,
                )
            )
    return local_order


@functools.lru_cache(maxsize=None)
def _build_dualpipev_cached(p, m, validate, recv_placement, fuse_bw):
    """Pure function: (p, m, validate, recv_placement, fuse_bw) -> local_order.

    CACHED because the executor calls it EVERY iteration. Generation is
    run_schedule_passes + validate_communication, i.e. O(M^2) python that runs
    serially before any GPU work is enqueued, so it lands directly in median_ms
    and -- being no property of the schedule -- biases the measurement along the
    swept M axis. That is the defect found and removed for zb_v / v_min /
    v_half / chimera / bitpipe; do not reintroduce it here. Compute nodes are
    exactly 6*M per device (2 chunks x F/B/W x M) plus comm -- the SAME count as
    v_min / v_half, so the generation cost should land in the same range rather
    than bitpipe's. PP_SCHED_CACHE=0 reproduces the uncached behaviour for A/B.

    Safe because the executor only READS the returned nodes. ScheduledNode is a
    mutable dataclass: an executor that mutates one in place corrupts every
    later iteration.
    """
    z = _zbv()
    cfg = z.GraphConfig(
        mem_f=[1.0] * p,
        mem_b=[0.0] * p,
        mem_w=[-1.0] * p,
        # NOT [2p]*p as build_vshape_schedule uses: DualPipeV peaks at 2p+1
        # chunk-activations, so a 2p ceiling is a false statement about this
        # schedule. run_schedule_passes ignores max_mem (it is the greedy
        # solver's input), so None is both correct and inert.
        max_mem=None,
        cost_f=[1.0] * p,
        cost_b=[1.0] * p,
        cost_w=[1.0] * p,
        cost_comm=0.0,
        n_stages=p,
        n_micro=m,
        max_chunks=2,               # => num_layer_groups() == 2p  (see header)
    )
    local_order = build_dualpipev_order(p, m, fuse_bw=fuse_bw)
    sched = z.run_schedule_passes(
        cfg, local_order, post_validation=False, validate=validate
    )
    if recv_placement == "lazy":
        from megatron.core.pipeline_parallel.comm_placement import defer_recv_nodes
        sched = defer_recv_nodes(sched, validate=validate)
    return sched


def build_dualpipev_schedule(p: int, m: int, validate: bool = True,
                             recv_placement: str = None, fuse_bw: bool = None):
    """Full schedule (F/B/W + SEND/RECV + times), indexed by physical rank.

    recv_placement: 'asap' (default) keeps run_schedule_passes' placement;
    'lazy' moves each RECV to just before its consumer. 'asap' is the default
    for EVERY comm-node-driven policy on this box -- lazy measured 4% slower for
    v_half (TCP transport, comm-bound) and made no difference for chimera, so
    uniform asap keeps the comparison fair. Override with PP_RECV_PLACEMENT.

    NOTE the reference does the opposite: it batches recv_forward + recv_backward
    into ONE batch_isend_irecv and commits it immediately before the compute,
    i.e. lazy AND fused. Fused p2p measured ~1.6x slower for ZB-V here, so we do
    not copy it; PP_RECV_PLACEMENT=lazy is the closest available A/B.

    fuse_bw: emit FuncType.BW for the backwards the reference does not split,
    instead of B + an immediate W. Off by default; see DEVIATIONS 2.
    Override with DUALPIPEV_FUSE_BW=1.
    """
    # env is resolved OUTSIDE the cached function: it is not part of the key.
    if recv_placement is None:
        recv_placement = _os.environ.get("PP_RECV_PLACEMENT", "asap")
    assert recv_placement in ("lazy", "asap"), (
        f"PP_RECV_PLACEMENT must be 'asap' or 'lazy', got {recv_placement!r}"
    )
    if fuse_bw is None:
        fuse_bw = _os.environ.get("DUALPIPEV_FUSE_BW", "0") == "1"

    if _os.environ.get("PP_SCHED_CACHE", "1") == "0":
        return _build_dualpipev_cached.__wrapped__(
            p, m, validate, recv_placement, fuse_bw)
    return _build_dualpipev_cached(p, m, validate, recv_placement, fuse_bw)
