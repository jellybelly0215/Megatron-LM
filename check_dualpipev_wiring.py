#!/usr/bin/env python3
"""Is DualPipeV wired into every switch that needs it -- and none that it doesn't?

    python3 check_dualpipev_wiring.py [--root /autopp/Megatron-LM]

WHY THIS EXISTS. DualPipeV reuses ZB-V's layout, so its integration is "add the
label to the existing V-shape conditions". That makes the work easy and the
failure mode nasty: every one of those conditions is a WHITELIST keyed on the
PIPELINE_SCHEDULE string, and a whitelist you forget does not error -- it falls
through to a default that is wrong in a way nothing downstream notices:

  transformer_layer offset   -> interleaved staircase; a MIRROR PERMUTATION of the
                                V, so coverage and layers/rank still look correct
                                (demonstrated: verify_dualpipev_layout.py)
  parallel_state last_stage  -> physical rank p-1 declared the loss stage; the
                                dataset gate in pretrain_gpt builds the wrong
                                datasets on the wrong ranks
  training.get_model         -> post_process on rank p-1 instead of rank0/chunk1;
                                the model has no loss head where the schedule
                                expects one, and one where it does not
  utils._is_loss_rank        -> print_rank_last prints from a rank holding no
                                loss; lm-loss silently vanishes from the log
  schedules dispatch         -> the STOCK interleaved executor runs. This is the
                                zb_h2/zb_h2_exec failure: a different schedule
                                runs, nothing errors, the number is wrong.

"grep for dualpipev and eyeball it" is exactly what this replaces, because the
question is not "is it mentioned" but "is it mentioned at every site that
enumerates zb_v, and at no site that enumerates chimera/bitpipe".

The MUST-NOT half matters as much. DualPipeV is a SINGLE replica: it must not
touch sync_replica_weights, the p.shared grad-norm trick, wrap_finalize_model_grads
or the pair process groups. Over-wiring it there would allreduce a stage's
gradient with itself and halve nothing visibly.
"""
import argparse
import os
import re
import sys

LABEL = "dualpipev"

# (expected path HINT, regex that identifies the line, human description)
#
# The path is a HINT, not the lookup key: the ANCHOR resolves the file. Hardcoding
# paths was a defect. This tree keeps _is_loss_rank in
# megatron/core/training/utils.py, upstream mcore has megatron/training/utils.py,
# and a hardcoded path turns that difference into "anchor not found" -- a message
# that says nothing about DualPipeV and reads like the patch is missing. The
# checker now searches for files whose basename matches AND that contain the
# anchor, and REPORTS when the resolved path differs from the hint, so a moved
# file is visible instead of silent.
REQUIRED = [
    ("megatron/core/transformer/transformer_layer.py",
     r"_sched\s+in\s*\(\s*'zb_v'",
     "layer offset: V unit L/(2*PP) and stage_of. Without it -> interleaved "
     "staircase, a mirror permutation that passes coverage and layers/rank."),
    ("megatron/core/parallel_state.py",
     r"_sched\s+in\s*\(\s*'zb_v'",
     "is_pipeline_last_stage: loss is (rank0, chunk1), not physical rank p-1. "
     "NOTE is_pipeline_FIRST_stage needs NO edit -- its default already returns "
     "rank0 and vp_stage==0, which is stage 0 of the V."),
    ("megatron/training/training.py",
     r"_zbv\s*=\s*_sched\s+in\s*\(\s*'zb_v'",
     "get_model: post_process = is_pp_first_stage and is_vp_last_stage "
     "-> (rank0, chunk1). pre_process needs no branch (default is already "
     "rank0/chunk0)."),
    ("megatron/core/training/utils.py",
     r"_sched\s+in\s*\(\s*'zb_v'",
     "_is_loss_rank -> print_rank_last. Without it lm-loss disappears from the "
     "log, which is cosmetic but is also how a broken run looks healthy."),
    # logical_position.py is deliberately NOT here. Its _RULES entry sits three
    # lines below the "zb_v" anchor, outside the window below, so this check
    # false-positived on a CORRECTLY patched tree -- and did so identically on the
    # real tree, which made a fully wired tree look like it was missing E5. The
    # MUST_EXIST entry checks the exact dict line anywhere in the file, which is
    # precise; two checks where one is a heuristic just manufacture noise.
    ("megatron/core/pipeline_parallel/schedules.py",
     r"'v_half',\s*'chimera',\s*'bitpipe'",
     "get_forward_backward_func FALL-THROUGH ASSERT tuple. The dispatch branch "
     "alone is not enough: this assert is what turns a missing branch into a "
     "crash instead of a silently wrong measurement (the zb_h2/zb_h2_exec bug)."),
]

# Regexes that must MATCH SOMEWHERE in the file. Distinct from REQUIRED, which
# asks "does this existing line mention the label": these ask "does this new
# thing exist at all". A dispatch branch and an assert are different failures.
MUST_EXIST = [
    ("megatron/core/pipeline_parallel/schedules.py", r"_sched\s*==\s*'dualpipev'",
     "dispatch branch: elif _sched == 'dualpipev': "
     "forward_backward_func = forward_backward_dualpipev_pipelining"),
    ("megatron/core/pipeline_parallel/schedules.py", r"def forward_backward_dualpipev_pipelining",
     "the executor itself must be appended to schedules.py"),
    ("megatron/core/pipeline_parallel/logical_position.py", r'"dualpipev"\s*:\s*\(_zbv_first,\s*_zbv_last\)',
     'the _RULES entry, aliased to the ZB-V rules (identical layout)'),
    ("megatron/core/pipeline_parallel/dualpipev_schedule.py", r"def build_dualpipev_schedule",
     "the schedule generator must live in megatron/core/pipeline_parallel/"),
]

# Sites that must NOT gain the label: replica machinery (DualPipeV has ONE
# replica) and the two policies whose branches would compute the wrong chunk size.
FORBIDDEN = [
    ("megatron/core/pipeline_parallel/chimera_replica.py",
     "pair process groups / replica weight sync"),
    ("megatron/core/pipeline_parallel/bitpipe_replica.py",
     "pair process groups / replica weight sync"),
]
FORBIDDEN_LINES = [
    ("megatron/training/training.py", r"sync_replica_weights",
     "replica weight sync -- single replica, nothing to sync"),
    ("megatron/training/training.py", r"wrap_finalize_model_grads",
     "stage-replica gradient allreduce -- would sum a stage with itself"),
    ("megatron/training/training.py", r"p\.shared\s*=\s*True",
     "grad-norm double-count fix -- there is no double count with one replica"),
    ("megatron/core/transformer/transformer_block.py",
     r"_sched\s*==\s*'chimera'|_sched\s*==\s*'bitpipe'",
     "get_num_layers_to_build: the generic else already yields L/(p*vp) = "
     "L/(2*PP). The chimera branch gives L/PP (2x model) and the bitpipe branch "
     "asserts vp_size==4. VERIFIED EMPIRICALLY: #layers=2 at L=16, PP=4."),
]


# Verification / tooling scripts. They legitimately name every policy (reference
# tables, comparison targets, and in this file's case its own regexes), so the
# open sweep must skip them or it drowns the real findings. Learned the hard way:
# the first run on the real tree produced 24 false FAILs and 17 false REVIEWs
# around ONE genuine miss, and a checker with that ratio trains you to skim.
TOOLING = ("verify_", "check_", "add_", "sweep_", "layer_wgrad_compare",
           "measure_pp", "gate")


def is_tooling(path):
    b = os.path.basename(path)
    return b.startswith(TOOLING) or b.endswith("_test.py")


def resolve(root, hint, anchor):
    """Files that could be `hint` AND actually contain `anchor`.

    Basename match (fork-tolerant) filtered by the anchor (specific). A tree with
    twelve utils.py yields exactly the one that has the line, so the other eleven
    can no longer produce "anchor not found" noise -- which is what buried the one
    genuine finding on the first real run.
    """
    base = os.path.basename(hint)
    cands, anchored = [], []
    for d, _sub, files in os.walk(root):
        if any(x in d for x in (".git", "__pycache__", "site-packages", ".venv")):
            continue
        if base not in files:
            continue
        path = os.path.join(d, base)
        if is_tooling(path):
            continue
        cands.append(path)
        try:
            if re.search(anchor, open(path, encoding="utf-8",
                                      errors="replace").read()):
                anchored.append(path)
        except OSError:
            pass
    return cands, anchored


def find(root, target):
    """Match by PATH SUFFIX, e.g. 'megatron/training/utils.py'.

    Basename matching was a defect, not a shortcut: a real Megatron tree has a
    dozen files called utils.py, and the checker emitted one FAIL per file that
    did not contain the anchor -- 24 of them -- for a target that was in fact
    correctly wired. Path suffixes make each target address exactly one file.
    """
    target = target.replace("\\", "/")
    hits = []
    for d, _sub, files in os.walk(root):
        if any(x in d for x in (".git", "__pycache__", "site-packages", ".venv")):
            continue
        for f in files:
            path = os.path.join(d, f)
            if path.replace("\\", "/").endswith("/" + target) or \
                    os.path.relpath(path, root).replace("\\", "/") == target:
                hits.append(path)
    return hits


def scan(root):
    fails, warns, oks = [], [], []

    for hint, pat, why in REQUIRED:
        cands, anchored = resolve(root, hint, pat)
        if not cands:
            fails.append(f"[{hint}] no file named {os.path.basename(hint)} under "
                         f"{root}")
            continue
        if not anchored:
            fails.append(
                f"[{hint}] anchor {pat!r} found in NONE of "
                f"{len(cands)} candidate file(s). Either the line was refactored "
                f"(this checker is stale) or this tree does not have that switch. "
                f"It is NOT evidence that DualPipeV is unwired -- do not read it "
                f"as 'not patched'.")
            continue
        if len(anchored) > 1:
            warns.append(f"[{hint}] anchor matches {len(anchored)} files: "
                         f"{[os.path.relpath(x, root) for x in anchored]}. All are "
                         f"checked; narrow the anchor if that is not intended.")
        for path in anchored:
            rel = os.path.relpath(path, root).replace("\\", "/")
            if not rel.endswith(hint.replace("\\", "/")):
                warns.append(f"[{hint}] resolved to {rel} instead -- the file moved "
                             f"in this tree. Update the hint so the next reader is "
                             f"not misled.")
            lines = open(path, encoding="utf-8",
                         errors="replace").read().split("\n")
            for i, l in enumerate(lines):
                if not re.search(pat, l):
                    continue
                ln = i + 1
                # The label must be on the anchor line or the next WINDOW-1 lines.
                # Valid ONLY for anchors that ARE the enumeration (a tuple on one
                # line, or wrapped over two). Anything further away belongs in
                # MUST_EXIST: a 3-line window false-positived on a correctly
                # patched logical_position.py, whose _RULES entry sits 3 lines
                # below the "zb_v" line, and made a fully wired tree look broken.
                WINDOW = 3
                if LABEL in "\n".join(lines[i:i + WINDOW]):
                    oks.append(f"[{rel}:{ln}] wired")
                else:
                    fails.append(f"[{rel}:{ln}] MISSING {LABEL!r}\n"
                                 f"      {l.strip()[:100]}\n"
                                 f"      why it matters: {why}")

    for base, pat, why in MUST_EXIST:
        paths = find(root, base)
        if not paths:
            fails.append(f"[{base}] NOT FOUND under {root} -- {why}")
            continue
        for path in paths:
            txt = open(path, encoding="utf-8", errors="replace").read()
            if re.search(pat, txt):
                oks.append(f"[{base}] present: {pat}")
            else:
                fails.append(f"[{base}] MISSING: {why}\n"
                             f"      expected to find /{pat}/")

    for base, why in FORBIDDEN:
        for path in find(root, base):
            txt = open(path, encoding="utf-8", errors="replace").read()
            if LABEL in txt:
                fails.append(f"[{base}] must NOT mention {LABEL!r} ({why})")
            else:
                oks.append(f"[{base}] correctly untouched")

    for base, pat, why in FORBIDDEN_LINES:
        for path in find(root, base):
            lines = open(path, encoding="utf-8",
                         errors="replace").read().split("\n")
            for i, l in enumerate(lines):
                if re.search(pat, l):
                    window = "\n".join(lines[max(0, i - 3):i + 2])
                    if LABEL in window:
                        fails.append(f"[{base}:{i+1}] {LABEL!r} appears near "
                                     f"{pat!r} -- {why}")

    # Open sweep: any OTHER line enumerating zb_v that we have not accounted for.
    # Scoped to the runtime package and with tooling excluded -- see TOOLING.
    known = {os.path.basename(b) for b, _p, _w in REQUIRED}
    sweep_root = os.path.join(root, "megatron")
    if not os.path.isdir(sweep_root):
        sweep_root = root
    seen = set()
    for d, _sub, files in os.walk(sweep_root):
        if any(x in d for x in (".git", "__pycache__", "site-packages")):
            continue
        for f in files:
            if not f.endswith(".py"):
                continue
            path = os.path.join(d, f)
            if is_tooling(path):
                continue
            try:
                lines = open(path, encoding="utf-8",
                             errors="replace").read().split("\n")
            except OSError:
                continue
            # If the file mentions the label ANYWHERE it has already been
            # considered; a per-line window would flag a correct file whose entry
            # simply sits a few lines away. MUST_EXIST is what checks such files
            # precisely.
            if LABEL in "\n".join(lines):
                continue
            for i, l in enumerate(lines):
                if "'zb_v'" not in l and '"zb_v"' not in l:
                    continue
                if l.lstrip().startswith("#"):
                    continue
                if LABEL in "\n".join(lines[i:i + 3]):
                    continue
                if f in known:
                    continue                      # addressed by REQUIRED above
                key = (f, l.strip()[:60])
                if key in seen:
                    continue
                seen.add(key)
                rel = os.path.relpath(path, root)
                warns.append(f"[{rel}:{i+1}] enumerates zb_v without {LABEL!r} -- "
                             f"review whether DualPipeV belongs here\n"
                             f"      {l.strip()[:100]}")
    return fails, warns, oks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    fails, warns, oks = scan(a.root)

    print(f"=== DualPipeV wiring check  root={os.path.abspath(a.root)} ===\n")
    if a.verbose:
        for o in oks:
            print("  ok  ", o)
        print()
    for w in warns:
        print("  REVIEW:", w)
    if warns:
        print()
    for f in fails:
        print("  FAIL:  ", f)
    print(
        f"\nwired: {len(oks)}   review: {len(warns)}   failures: {len(fails)}")
    print("RESULT:", "PASS" if not fails else "FAIL")
    print("\nNOTE: this checks WIRING ONLY -- that each switch mentions the label.")
    print("It cannot tell whether the branch does the right thing. That is")
    print("verify_dualpipev_layout.py (placement), verify_dualpipev.py (order),")
    print("and the wgrad compare against ZB-V at --rtol 0 (numerics).")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
