# ruff: noqa: T201, PLC0415
"""Verify Ulysses sequence parallelism produces identical results to non-SP.

Run with:
    torchrun --standalone --nproc_per_node=2 tests/integration/test_sp_correctness.py

Tests:
  1. All-to-all round-trip: scatter then gather recovers the original tensor.
  2. Attention equivalence: SP attention output matches direct full attention.
  3. Gradient equivalence: gradients through SP match gradients without SP.
  4. DSpark updates with GQA and five-layer MLA + SWA, including cross-rank windows.
"""

from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.attention.flex_attention import create_block_mask


def _causal(_b, _h, q_idx, kv_idx):
    return q_idx >= kv_idx


def _attention(query, key, value, attention_mask):
    from speculators.models.attention import _attention_tile, run_flex_attention

    if query.device.type == "cpu":
        q_idx = torch.arange(query.shape[2])[:, None]
        kv_idx = torch.arange(key.shape[2])[None, :]
        return _attention_tile(
            query, key, value, _causal(0, 0, q_idx, kv_idx), query.shape[-1] ** -0.5
        )
    return run_flex_attention(query, key, value, attention_mask, scaling=None)


def _a2a(x, scatter_dim, gather_dim):
    import speculators.train.sequence_parallel  # noqa: F401

    return torch.ops.speculators.all_to_all_sp(x, scatter_dim, gather_dim)


def check_round_trip(rank, device):
    """Scatter then gather should recover the original tensor."""
    torch.manual_seed(42)
    x = torch.randn(1, 8, 256, 64, device=device, dtype=torch.bfloat16)

    scattered = _a2a(x, 1, 2)
    recovered = _a2a(scattered, 2, 1)

    max_diff = (x - recovered).abs().max().item()
    if rank == 0:
        status = "PASS" if max_diff < 1e-6 else "FAIL"
        print(f"[Round-trip] max diff = {max_diff:.2e}  {status}")
    return max_diff < 1e-6


def check_attention_equivalence(sp_size, rank, device):
    """SP scatter->attention->gather should match direct attention."""
    from speculators.train.sequence_parallel import (
        maybe_replicate_kv_heads,
    )

    torch.manual_seed(42)
    B, H, S_full, D = 1, 8, 256, 64
    S_local = S_full // sp_size

    q_full = torch.randn(B, H, S_full, D, device=device, dtype=torch.bfloat16)
    k_full = torch.randn(B, H, S_full, D, device=device, dtype=torch.bfloat16)
    v_full = torch.randn(B, H, S_full, D, device=device, dtype=torch.bfloat16)

    full_mask = create_block_mask(
        _causal, B=None, H=None, Q_LEN=S_full, KV_LEN=S_full, device=device
    )
    ref = _attention(q_full, k_full, v_full, full_mask)

    q_local = q_full[:, :, rank * S_local : (rank + 1) * S_local, :]
    k_local = k_full[:, :, rank * S_local : (rank + 1) * S_local, :]
    v_local = v_full[:, :, rank * S_local : (rank + 1) * S_local, :]

    k_rep, v_rep = maybe_replicate_kv_heads(k_local, v_local, sp_size)
    q_sp = _a2a(q_local, 1, 2)
    k_sp = _a2a(k_rep, 1, 2)
    v_sp = _a2a(v_rep, 1, 2)

    sp_out = _attention(q_sp, k_sp, v_sp, full_mask)
    sp_out = _a2a(sp_out, 2, 1)

    ref_local = ref[:, :, rank * S_local : (rank + 1) * S_local, :]

    max_diff = (ref_local - sp_out).abs().max().item()
    mean_diff = (ref_local - sp_out).abs().mean().item()
    if rank == 0:
        status = "PASS" if max_diff < 5e-2 else "FAIL"
        print(
            f"[Attention]  max diff = {max_diff:.2e}, "
            f"mean diff = {mean_diff:.2e}  {status}"
        )
    return max_diff < 5e-2


def check_gradient_equivalence(sp_size, rank, device):
    """Gradients through SP path should match gradients without SP."""
    from speculators.train.sequence_parallel import (
        maybe_replicate_kv_heads,
    )

    torch.manual_seed(42)
    B, H, S_full, D = 1, 8, 256, 64
    S_local = S_full // sp_size

    q_full = torch.randn(
        B,
        H,
        S_full,
        D,
        device=device,
        dtype=torch.bfloat16 if device.type == "npu" else torch.float32,
    )
    k_full = torch.randn(
        B,
        H,
        S_full,
        D,
        device=device,
        dtype=torch.bfloat16 if device.type == "npu" else torch.float32,
    )
    v_full = torch.randn(
        B,
        H,
        S_full,
        D,
        device=device,
        dtype=torch.bfloat16 if device.type == "npu" else torch.float32,
    )

    full_mask = create_block_mask(
        _causal, B=None, H=None, Q_LEN=S_full, KV_LEN=S_full, device=device
    )

    q_ref = q_full.clone().requires_grad_(True)
    k_ref = k_full.clone().requires_grad_(True)
    v_ref = v_full.clone().requires_grad_(True)
    ref_out = _attention(q_ref, k_ref, v_ref, full_mask)
    ref_out.sum().backward()

    sl = slice(rank * S_local, (rank + 1) * S_local)
    q_local = q_full[:, :, sl, :].clone().requires_grad_(True)
    k_local = k_full[:, :, sl, :].clone().requires_grad_(True)
    v_local = v_full[:, :, sl, :].clone().requires_grad_(True)

    k_rep, v_rep = maybe_replicate_kv_heads(k_local, v_local, sp_size)
    q2 = _a2a(q_local, 1, 2)
    k2 = _a2a(k_rep, 1, 2)
    v2 = _a2a(v_rep, 1, 2)

    sp_out = _attention(q2, k2, v2, full_mask)
    sp_out = _a2a(sp_out, 2, 1)
    sp_out.sum().backward()

    assert q_ref.grad is not None
    assert q_local.grad is not None
    q_ref_local = q_ref.grad[:, :, sl, :]
    q_max = (q_ref_local - q_local.grad).abs().max().item()
    tolerance = 0.05 if device.type == "npu" else 1e-4
    if rank == 0:
        status = "PASS" if q_max < tolerance else "FAIL"
        print(f"[Gradients]  Q grad max diff = {q_max:.2e}  {status}")
    return q_max < tolerance


def check_npu_window_exchange(sp_size, rank, device):
    """Compare compact, padded BF16 BNSD tiles with a dense FP32 reference."""
    from speculators.models.attention import _attention_tile
    from speculators.models.dflash.attention import (
        AnchorWindowMask,
        create_anchor_block_mask_mod,
    )
    from speculators.train.sequence_parallel import dflash_flex_attention_forward

    ctx, block, window = 256, 7, 32
    anchors = torch.tensor([4, 60, 70, 121, 129, 134, 201, 0], device=device)
    docs = torch.zeros(ctx, device=device, dtype=torch.long)
    mask, nq, nk = create_anchor_block_mask_mod(docs, ctx, anchors, block, True, window)
    plan = AnchorWindowMask(mask, anchors, ctx, block, window)
    qi = torch.arange(nq, device=device)
    zero = qi.new_zeros(())
    allowed = mask(zero, zero, qi[:, None], torch.arange(nk, device=device)[None, :])
    rng = torch.Generator().manual_seed(123)
    full = [
        torch.randn(1, 8, n, 64, generator=rng).to(device, torch.bfloat16)
        for n in (nq, nk, nk)
    ]

    def local(tensor):
        if tensor.size(2) == nq:
            return tensor.chunk(sp_size, dim=2)[rank]
        context, noise = tensor.split([ctx, nq], dim=2)
        return torch.cat(
            (context.chunk(sp_size, dim=2)[rank], noise.chunk(sp_size, dim=2)[rank]),
            dim=2,
        )

    reference = [t.float().requires_grad_() for t in full]
    inputs = [local(t).contiguous().requires_grad_() for t in full]
    scale = 48**-0.5
    q_full, k_full, v_full = reference
    expected = _attention_tile(q_full, k_full, v_full, allowed, scale)
    q, k, v = inputs
    actual, _ = dflash_flex_attention_forward(
        torch.nn.Identity(), q, k, v, plan, scaling=scale
    )
    actual = actual.transpose(1, 2)
    torch.testing.assert_close(actual.float(), local(expected), atol=0.03, rtol=0.03)
    grad = torch.randn(expected.shape, generator=rng).to(device, torch.bfloat16)
    expected_grads = torch.autograd.grad(expected, reference, grad.float())
    actual_grads = torch.autograd.grad(actual, inputs, local(grad))
    for got, want in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(got.float(), local(want), atol=0.05, rtol=0.05)


def check_dspark_training(device, *, fsdp=False, mla_swa=False):
    """Compare one optimizer update with the unsharded packed training step."""
    from speculators.losses import resolve_loss_config
    from speculators.train import distributed
    from tests.unit.models.test_dflash_family_contracts import make_contract_model

    sp_size = distributed.get_sp_size()
    rank = distributed.get_sp_rank()
    options: dict[str, object] = {"num_attention_heads": max(2, sp_size)}
    if mla_swa:
        options.update(
            {
                "num_hidden_layers": 5,
                "block_size": 7,
                "use_mla": True,
                "mla_qk_nope_head_dim": 8,
                "mla_qk_rope_head_dim": 4,
                "mla_v_head_dim": 8,
                "use_sliding_window": True,
                "sliding_window": 8,
                "layer_types": ["sliding_attention"] * 5,
            }
        )
    model = make_contract_model("dspark", sample_from_anchor=True, **options)
    if mla_swa:
        assert model.layers[0].self_attn.sliding_window == 8
        assert model.uses_sliding_window_attn
        assert not model.uses_full_attn
    # The fixture uses eager attention. Install the packed attention path.
    from torch.nn.attention.flex_attention import create_block_mask

    model._attn_impl = "simple_flex_attention"
    model._create_mask_fn = create_block_mask
    model.config.transformer_layer_config._attn_implementation = "simple_flex_attention"
    model = model.to(device)
    reference = make_contract_model("dspark", sample_from_anchor=True, **options).to(
        device
    )
    torch.manual_seed(32)
    seq_len = 128
    batch = {
        "hidden_states": torch.randn(1, seq_len, 32).to(device),
        "input_ids": torch.randint(0, 32, (1, seq_len)).to(device),
        "loss_mask": torch.cat((torch.ones(1, 30), torch.zeros(1, 98)), dim=1).to(
            device
        ),
        "verifier_last_hidden_states": torch.randn(1, seq_len, 16).to(device),
        "document_ids": torch.arange(seq_len)
        .div(64, rounding_mode="floor")
        .unsqueeze(0)
        .to(device),
        "position_ids": (torch.arange(seq_len) % 64).unsqueeze(0).to(device),
    }
    if mla_swa:
        # One document crosses the SP=2 boundary at 64. Select exactly seven
        # anchors so the last block is padding and the window at 65 spans ranks.
        batch["document_ids"].zero_()
        batch["position_ids"] = torch.arange(seq_len, device=device).unsqueeze(0)
        batch["loss_mask"].zero_()
        batch["loss_mask"][:, 63:70] = 1
    loss_kwargs = {
        "max_anchors": 8,
        "loss_config": resolve_loss_config(
            '{"ce": 0.1, "tv": 0.9}' if mla_swa else "ce", "eager"
        ),
    }
    # Seed immediately before each forward to use the same sampled anchors.
    if device.type == "npu":
        torch.get_device_module("npu").manual_seed(44)
    torch.manual_seed(44)
    from unittest.mock import patch

    # The unsharded reference must start at context offset zero on every rank.
    with (
        patch.object(distributed, "_sp_size", 1),
        patch.object(distributed, "_sp_rank", 0),
    ):
        ref_opt = torch.optim.SGD(reference.parameters(), lr=0.1)
        _, expected_loss, _ = reference(**batch, **loss_kwargs)
        expected_loss.backward()
        ref_opt.step()

    if fsdp:
        distributed.apply_fully_sharded(model, param_dtype=torch.float32)
        wrapped = model
    else:
        wrapped = torch.nn.parallel.DistributedDataParallel(
            model, process_group=distributed.get_dp_group()
        )
    optimizer = torch.optim.SGD(wrapped.parameters(), lr=0.1)
    batch["hidden_states"] = batch["hidden_states"].chunk(sp_size, dim=1)[rank]
    if device.type == "npu":
        torch.get_device_module("npu").manual_seed(44)
    torch.manual_seed(44)
    _, loss, _ = wrapped(**batch, **loss_kwargs)
    loss.backward()
    distributed.synchronize_sp_gradients(wrapped)
    optimizer.step()
    torch.testing.assert_close(loss, expected_loss, atol=1e-4, rtol=5e-4)
    for actual, expected in zip(
        model.parameters(), reference.parameters(), strict=True
    ):
        if fsdp and hasattr(actual, "full_tensor"):
            actual = actual.full_tensor()
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=5e-4)
    return True


def main():
    from speculators.train.distributed import _init_sp_process_groups

    require_npu = os.environ.get("SPECULATORS_SP_TEST_DEVICE") == "npu"
    if require_npu:
        import torch_npu  # type: ignore[import-not-found]  # noqa: F401

    local_rank = int(os.environ["LOCAL_RANK"])
    accelerator = torch.accelerator.current_accelerator(check_available=True)
    if require_npu and (accelerator is None or accelerator.type != "npu"):
        raise RuntimeError("NPU validation requested but no active NPU was detected")
    device = (
        torch.device(accelerator.type, local_rank)
        if accelerator
        else torch.device("cpu")
    )
    if accelerator is not None:
        torch.accelerator.set_device_index(local_rank)
    backend = dist.get_default_backend_for_device(device)
    dist.init_process_group(backend, timeout=timedelta(seconds=120))
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        _init_sp_process_groups(rank, world_size, sp_size=world_size)
        if rank == 0:
            print(f"Testing SP correctness with {world_size} {device.type} ranks")
        checks = (
            check_round_trip(rank, device),
            check_attention_equivalence(world_size, rank, device),
            check_gradient_equivalence(world_size, rank, device),
            check_dspark_training(device),
            check_dspark_training(device, mla_swa=True),
        )
        if device.type == "npu":
            check_npu_window_exchange(world_size, rank, device)
        if accelerator is not None and os.environ.get("SPECULATORS_SP_TEST_FSDP"):
            check_dspark_training(device, fsdp=True)
            check_dspark_training(device, fsdp=True, mla_swa=True)
        if not all(checks):
            raise AssertionError("Ulysses equivalence check failed")
        if rank == 0:
            print("All tests passed.")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
