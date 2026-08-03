#!/usr/bin/env python3
"""Method-B verification: ZB-V split backward (B then deferred W) produces
EXACTLY the same weight gradient as a standard one-shot backward.

This isolates the ONE thing ZB-V changes about gradient computation: it splits
each backward into B (input-grad / dgrad now) and W (weight-grad later, via
WeightGradStore deferred closures), instead of computing dgrad+wgrad together.
Everything else (pipeline comm, V-shape layout, data loading, weight init,
checkpoint mapping) is irrelevant to THIS question and is excluded here.

If split and non-split accumulate the same `weight.main_grad` on the same
weights / activations / upstream grad, then the split-backward machinery is
numerically correct -- which, combined with the static schedule check
(zbv_schedule_check.py) and the verified comm (send_norm==recv_norm after the
dtype fix), completes ZB-V correctness without needing a cross-run wgrad diff.

Run on a SINGLE GPU (no torchrun, PP=1, TP=1):
  python zbv_split_backward_check.py

Requires: the megatron `local` linear path (RowParallelLinear /
ColumnParallelLinear via linear_with_grad_accumulation_and_async_allreduce)
with gradient_accumulation_fusion + main_grad, exactly as ZB-V uses it.
"""
import os
import sys
import torch

# Single-process group so parallel_state / tp_group calls resolve.
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29555")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")


def main():
    if not torch.cuda.is_available():
        print("SKIP: needs CUDA (main_grad / fused wgrad accum are GPU-only)")
        sys.exit(2)

    torch.distributed.init_process_group(backend="nccl", world_size=1, rank=0)
    torch.cuda.set_device(0)

    from megatron.core import parallel_state
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1
    )
    torch.manual_seed(1234)

    from megatron.core.tensor_parallel.layers import (
        linear_with_grad_accumulation_and_async_allreduce as linear_fn,
    )
    from megatron.core.pipeline_parallel.weight_grad_store import WeightGradStore

    tp_group = parallel_state.get_tensor_model_parallel_group()

    S, B, H, Hout = 16, 4, 64, 128   # small but non-trivial
    dtype = torch.bfloat16
    dev = torch.cuda.current_device()

    def make_weight():
        w = torch.randn(Hout, H, device=dev, dtype=dtype, requires_grad=True)
        # megatron grad-accum-fusion path requires a float32 main_grad buffer
        w.main_grad = torch.zeros(Hout, H, device=dev, dtype=torch.float32)
        if hasattr(w, "grad_added_to_main_grad"):
            delattr(w, "grad_added_to_main_grad")
        return w

    # identical inputs / weights / upstream grad for both runs
    base_input = torch.randn(S, B, H, device=dev, dtype=dtype)
    upstream = torch.randn(S, B, Hout, device=dev, dtype=dtype)

    def run(split):
        torch.manual_seed(1234)  # not strictly needed; weights set explicitly below
        w = make_weight()
        # pin identical weight values across both runs
        with torch.no_grad():
            w.copy_(REF_W)
        inp = base_input.clone().requires_grad_(True)

        out = linear_fn(
            inp, w, None,
            gradient_accumulation_fusion=True,
            allreduce_dgrad=False,
            sequence_parallel=False,
            grad_output_buffer=None,
            wgrad_deferral_limit=0,
            tp_group=tp_group,
        )
        if split:
            # ZB-V path: defer wgrad into the store during backward (B), then W.
            WeightGradStore.enable()
            try:
                torch.autograd.backward(out, grad_tensors=upstream)
            finally:
                WeightGradStore.disable()
            WeightGradStore.flush(0, chunk=0)
            # W: execute the deferred wgrad closures now
            WeightGradStore.pop(chunk=0)
            WeightGradStore.assert_empty()
        else:
            # standard path: dgrad+wgrad in one backward
            torch.autograd.backward(out, grad_tensors=upstream)

        return w.main_grad.clone(), inp.grad.clone()

    # shared reference weight values
    global REF_W
    REF_W = torch.randn(Hout, H, device=dev, dtype=dtype)

    wg_split, dg_split = run(split=True)
    wg_ref, dg_ref = run(split=False)

    def report(name, a, b):
        a32, b32 = a.float().reshape(-1), b.float().reshape(-1)
        max_abs = (a32 - b32).abs().max().item()
        denom = b32.abs().max().item() + 1e-12
        rel = max_abs / denom
        na, nb = a32.norm().item(), b32.norm().item()
        cos = torch.dot(a32, b32).item() / (na * nb + 1e-12)
        print(f"  {name:12s} max|d|={max_abs:.3e} rel={rel:.3e} "
              f"cos={cos:+.6f} |split|/|ref|={na / (nb + 1e-12):.6f}")
        return max_abs, rel

    print("=== Method-B: split-backward (B/W) vs standard backward ===")
    print(f"  shapes: input={tuple(base_input.shape)} weight={(Hout, H)} dtype={dtype}")
    wmax, wrel = report("wgrad", wg_split, wg_ref)
    dmax, drel = report("dgrad", dg_split, dg_ref)

    # bf16 fused accum is not bit-identical to a single matmul; allow a tiny tol.
    TOL = 5e-3
    ok = (wrel < TOL) and (drel < TOL)
    print()
    if ok:
        print(f"PASS: split B/W gradients match standard backward "
              f"(wgrad rel={wrel:.2e}, dgrad rel={drel:.2e}, tol={TOL:.0e})")
        sys.exit(0)
    else:
        print(f"FAIL: split B/W diverges from standard backward "
              f"(wgrad rel={wrel:.2e}, dgrad rel={drel:.2e}, tol={TOL:.0e})")
        sys.exit(1)


if __name__ == "__main__":
    main()