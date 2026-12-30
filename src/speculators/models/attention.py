"""Shared attention utilities for speculator models.

This module contains attention functions and utilities shared across different
speculator architectures (EAGLE3, DFlash, etc.) to avoid code duplication.
"""

import json
import os
from collections.abc import Callable
from typing import cast

import torch
from torch.nn.attention.flex_attention import (
    BlockMask,
    FlexKernelOptions,
    flex_attention,
)
from torch.nn.attention.flex_attention import (
    create_mask as _create_mask,
)
from torch.utils.checkpoint import checkpoint
from transformers.modeling_utils import AttentionInterface

from speculators.models.utils import conditional_torch_compile

# Compile flex attention on CUDA to avoid dense scores during checkpoint recompute.
_compiled_flex_attention = conditional_torch_compile(flex_attention)

# ~99 KB per block on sm_120 (RTX PRO 6000 / RTX 5090) and sm_89 (L40S / 4090);
# inductor's default flex backward tiles for head_dim > 128 need ~112 KB.
_LOW_SHARED_MEMORY_BYTES = 128 * 1024
_MAX_DEFAULT_TILE_HEAD_DIM = 128
_NPU_FUSED_MAX_KV_LENGTH = 32768
_NPU_TILE_MAX_SCORES = 8 * 1024 * 1024
_LOW_SHARED_MEMORY_KERNEL_OPTIONS = {
    "bwd_BLOCK_M1": 32,
    "bwd_BLOCK_N1": 32,
    "bwd_BLOCK_M2": 32,
    "bwd_BLOCK_N2": 32,
    "bwd_num_stages": 1,
}
# JSON dict, e.g. '{"bwd_BLOCK_M1": 16}'. Parsed once at import so the compiled
# forward only sees a constant: reading os.environ inside the traced function
# causes a dynamo graph break, which drops flex_attention out of the compiled
# graph and back to the dense-materializing eager path.
_ENV_KERNEL_OPTIONS = json.loads(
    os.environ.get("SPECULATORS_FLEX_KERNEL_OPTIONS", "null")
)


def flex_kernel_options(
    device: torch.device, head_dim: int
) -> FlexKernelOptions | None:
    """Flex ``kernel_options`` for this device, or None for inductor defaults.

    The low-shared-memory defaults assume bf16/fp16 training; fp32 needs
    smaller tiles still (e.g. 16x16), which can be forced via the
    ``SPECULATORS_FLEX_KERNEL_OPTIONS`` env var (a JSON dict,
    e.g. ``'{"bwd_BLOCK_M1": 16}'``) set before this module is imported.
    """
    if _ENV_KERNEL_OPTIONS is not None:
        return cast("FlexKernelOptions", dict(_ENV_KERNEL_OPTIONS))
    if device.type != "cuda" or head_dim <= _MAX_DEFAULT_TILE_HEAD_DIM:
        return None
    if torch.version.hip is not None:
        # ROCm reports device.type == "cuda", but torch binds
        # `shared_memory_per_block_optin` only on CUDA builds (it sits inside
        # `#ifndef USE_ROCM`), so there is nothing to probe here.
        return None
    props = torch.cuda.get_device_properties(device)
    # `getattr` because the property is NVIDIA-only and torch's stubs know
    # only the smaller static `shared_memory_per_block`.
    optin = getattr(props, "shared_memory_per_block_optin", None)
    if optin is not None and optin < _LOW_SHARED_MEMORY_BYTES:
        return cast("FlexKernelOptions", dict(_LOW_SHARED_MEMORY_KERNEL_OPTIONS))
    return None


def flex_attention_forward(
    module: torch.nn.Module,  # noqa: ARG001
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask,
    scaling: float | None = None,
    **_kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Shared flex attention forward with optional Ulysses sequence parallelism.

    When ``sp_size > 1``, Q/K/V are transposed via all-to-all from
    sequence-parallel layout ``(B, H, S_local, D)`` to head-parallel
    layout ``(B, H/sp, S_full, D)`` before attention, and the output
    is transposed back afterwards.

    Args:
        module: The attention module (unused but required for interface compatibility).
        query: Query tensor of shape (batch, num_heads, seq_len, head_dim).
        key: Key tensor of shape (batch, num_heads, seq_len, head_dim).
        value: Value tensor of shape (batch, num_heads, seq_len, head_dim).
        attention_mask: BlockMask for flex attention.
        scaling: Optional scaling factor for attention scores.
        **_kwargs: Additional unused kwargs for interface compatibility.

    Returns:
        Tuple of (attention_output, None) where attention_output has shape
        (batch, seq_len, num_heads, head_dim) and None represents no attention weights.
    """
    from speculators.train.distributed import get_sp_group, get_sp_size  # noqa: PLC0415
    from speculators.train.sequence_parallel import (  # noqa: PLC0415
        maybe_replicate_kv_heads,
        ulysses_gather,
        ulysses_scatter,
    )

    sp_size = get_sp_size()
    use_sp = sp_size > 1

    if use_sp:
        sp_group = get_sp_group()
        if sp_group is None:
            raise RuntimeError(
                "SP group did not initialize for sequence parallelism, \
                something went wrong!"
            )

        key, value = maybe_replicate_kv_heads(key, value, sp_size)

        q_len = query.shape[2]
        kv_len = key.shape[2]

        query = ulysses_scatter(query, sp_group, sp_size)

        if kv_len > q_len:
            # KV cache from TTT: K/V = [step0_local | step1_local | ...].
            # Scatter each step separately so the result is
            # [step0_full | step1_full | ...] matching the extended mask.
            k_parts = key.split(q_len, dim=2)
            v_parts = value.split(q_len, dim=2)
            key = torch.cat(
                [ulysses_scatter(k, sp_group, sp_size) for k in k_parts], dim=2
            )
            value = torch.cat(
                [ulysses_scatter(v, sp_group, sp_size) for v in v_parts], dim=2
            )
        else:
            key = ulysses_scatter(key, sp_group, sp_size)
            value = ulysses_scatter(value, sp_group, sp_size)

    attention_output = run_flex_attention(query, key, value, attention_mask, scaling)

    if use_sp:
        attention_output = ulysses_gather(attention_output, sp_group, sp_size)  # type: ignore[arg-type]

    attention_output = attention_output.transpose(1, 2).contiguous()
    return attention_output, None


def run_flex_attention(query, key, value, attention_mask, scaling):
    """Run packed attention on tensors already laid out by head."""
    if query.device.type == "npu":
        return _npu_packed_attention(query, key, value, attention_mask, scaling)

    query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    return _compiled_flex_attention(
        query,
        key,
        value,
        score_mod=None,
        block_mask=attention_mask,
        enable_gqa=query.shape[1] != key.shape[1],
        scale=scaling,
        kernel_options=flex_kernel_options(query.device, query.shape[-1]),
    )


@torch.compiler.disable
def _npu_packed_attention(query, key, value, mask_mod, scaling):
    """Fuse attention over bounded query tiles and recompute masks in backward."""
    from speculators.models.dflash.attention import AnchorWindowMask  # noqa: PLC0415

    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    if isinstance(mask_mod, AnchorWindowMask):
        # Keep strided projections as views until each tile packs its own KV.
        return mask_mod.attend(
            query,
            key,
            value,
            lambda q, k, v, allowed: _npu_attention_tile(
                q, k, v, allowed, scaling, align_window=True
            ),
        )
    query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    mask_mod = getattr(mask_mod, "mask_mod", mask_mod)
    kv_indices = torch.arange(key.shape[2], device=key.device)
    scores_per_query = query.shape[0] * query.shape[1] * key.shape[2]
    tile_size = min(128, max(16, (_NPU_TILE_MAX_SCORES // scores_per_query) // 16 * 16))

    def attend(q, k, v, start):
        allowed = None
        if mask_mod is not None:
            q_indices = torch.arange(start, start + q.shape[2], device=q.device)
            zero = q_indices.new_zeros(())
            allowed = mask_mod(zero, zero, q_indices[:, None], kv_indices[None, :])
        return _npu_attention_tile(q, k, v, allowed, scaling)

    return torch.cat(
        [
            checkpoint(attend, q, key, value, i * tile_size, use_reentrant=False)
            for i, q in enumerate(query.split(tile_size, dim=2))
        ],
        dim=2,
    )


def _npu_attention_tile(q, k, v, allowed, scaling, *, align_window=False):
    """Use aligned BNSD inputs for compact windows, including short tail tiles."""
    q_len, kv_len = q.size(2), k.size(2)
    q_pad, kv_pad = -q_len % 16, -kv_len % 16
    # Some CANN releases only support aligned lengths up to 32K.
    if (
        kv_len + kv_pad <= _NPU_FUSED_MAX_KV_LENGTH
        and (align_window or not (q_pad or kv_pad))
        and q.shape[-1] in (64, 80, 96, 120, 128, 256)
    ):
        import torch_npu  # type: ignore[import-not-found]  # noqa: PLC0415

        if q_pad:
            q = torch.nn.functional.pad(q, (0, 0, 0, q_pad))
            # Reuse a valid mask row so discarded queries never see all -inf.
            allowed = torch.cat((allowed, allowed[-1:].expand(q_pad, -1)), dim=0)
        if kv_pad:
            k = torch.nn.functional.pad(k, (0, 0, 0, kv_pad))
            v = torch.nn.functional.pad(v, (0, 0, 0, kv_pad))
            allowed = torch.nn.functional.pad(allowed, (0, kv_pad), value=False)
        return torch_npu.npu_fusion_attention(
            q.to(v.dtype).contiguous(),
            k.to(v.dtype).contiguous(),
            v.contiguous(),
            q.shape[1],
            "BNSD",
            atten_mask=None if allowed is None else ~allowed,
            scale=scaling,
            keep_prob=1.0,
            sparse_mode=0,
        )[0][:, :, :q_len]

    if align_window:
        # Very wide windows can exceed the score budget even after KV cropping.
        rows = max(1, _NPU_TILE_MAX_SCORES // (q.size(0) * q.size(1) * kv_len))
        if rows < q_len:
            return torch.cat(
                [
                    _attention_tile(part, k, v, mask, scaling)
                    for part, mask in zip(
                        q.split(rows, dim=2), allowed.split(rows), strict=True
                    )
                ],
                dim=2,
            )
    return _attention_tile(q, k, v, allowed, scaling)


def _attention_tile(query, key, value, allowed, scaling):
    """Compute one exact attention tile for unsupported fused-kernel shapes."""
    batch, heads, length, dim = query.shape
    kv_heads = key.shape[1]
    groups = heads // kv_heads
    # Broadcast K/V across query groups without replicating their storage.
    grouped_query = query.reshape(batch, kv_heads, groups * length, dim)
    scores = torch.matmul(grouped_query, key.transpose(-1, -2)).float() * scaling
    scores = scores.reshape(batch, heads, length, key.shape[2])
    if allowed is not None:
        scores = scores.masked_fill(~allowed, -torch.inf)
    probabilities = torch.softmax(scores, dim=-1).to(value.dtype)
    grouped_probs = probabilities.reshape(batch, kv_heads, groups * length, -1)
    return torch.matmul(grouped_probs, value).reshape(batch, heads, length, dim)


def create_float_mask(
    mask_mod: Callable,
    B: int | None = None,  # noqa: N803
    H: int | None = None,  # noqa: N803
    Q_LEN: int = 0,  # noqa: N803
    KV_LEN: int = 0,  # noqa: N803
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Wrap ``create_mask`` and convert the boolean result to a float mask.

    Non-flex attention backends (eager, SDPA) add the mask numerically
    (``scores + mask``) and need 0 for attended and ``-inf`` for masked.
    """
    bool_mask = _create_mask(
        mask_mod, B=B, H=H, Q_LEN=Q_LEN, KV_LEN=KV_LEN, device=device
    )
    float_mask = torch.zeros(bool_mask.shape, dtype=dtype, device=device)
    float_mask.masked_fill_(~bool_mask, float("-inf"))
    return float_mask


def block_mask_to_dense_attention_mask(
    block_mask: BlockMask, device: torch.device, dtype: torch.dtype
):
    attention_mask = torch.ones(block_mask.shape, device=device, dtype=dtype)

    for q_idx in range(attention_mask.shape[2]):
        attention_mask[0, 0, q_idx, :] = block_mask.mask_mod(
            torch.zeros(1, device=device, dtype=torch.long),
            torch.zeros(1, device=device, dtype=torch.long),
            torch.ones(1, device=device, dtype=torch.long) * q_idx,
            torch.arange(attention_mask.shape[3], device=device, dtype=torch.long),
        )
    return attention_mask


# Singleton registry for attention functions (shared across all models)
ALL_ATTENTION_FUNCTIONS = AttentionInterface()
ALL_ATTENTION_FUNCTIONS.register("simple_flex_attention", flex_attention_forward)


def _dflash_flex_attention_forward(*args, **kwargs):
    from speculators.train.sequence_parallel import (  # noqa: PLC0415
        dflash_flex_attention_forward,
    )

    return dflash_flex_attention_forward(*args, **kwargs)


ALL_ATTENTION_FUNCTIONS.register(
    "dflash_flex_attention", _dflash_flex_attention_forward
)
