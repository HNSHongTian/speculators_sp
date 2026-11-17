"""Ascend tensor-format compatibility helpers for the replicated draft model."""

# Delay accelerator imports until execution and use the evaluator's internal hooks.
# ruff: noqa: PLC0415, SLF001
from __future__ import annotations

from types import MethodType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

ACL_FORMAT_ND = 2
SEQUENCE_NDIM = 3


def _cast_tensor_to_nd(value: Any) -> Any:
    import torch

    if not isinstance(value, torch.Tensor) or value.device.type != "npu":
        return value

    import torch_npu

    return torch_npu.npu_format_cast(value, ACL_FORMAT_ND)


def install_draft_kv_projection_nd_hooks(
    draft_model: Any,
    *,
    cast_fn: Callable[[Any], Any] | None = None,
) -> int:
    """Normalize every draft K/V projection output before attention cat()."""
    existing = getattr(draft_model, "_dspark_npu_format_hook_handles", None)
    if existing is not None:
        return len(existing)

    formatter = cast_fn or _cast_tensor_to_nd

    def normalize_output(_module: Any, _inputs: Any, output: Any) -> Any:
        return formatter(output)

    handles = []
    for module_name, module in draft_model.named_modules():
        if module_name.endswith(("self_attn.k_proj", "self_attn.v_proj")):
            handles.append(module.register_forward_hook(normalize_output))

    if not handles:
        raise RuntimeError(
            "Could not find draft self_attn.k_proj/v_proj modules for Ascend "
            "format normalization."
        )

    draft_model._dspark_npu_format_hook_handles = tuple(handles)
    return len(handles)


def _empty_nd(left: Any, shape: tuple[int, ...]) -> Any:
    """Allocate an attention buffer in an explicit base ND format."""
    import torch

    if left.device.type != "npu":
        return torch.empty(shape, dtype=left.dtype, device=left.device)

    import torch_npu

    empty_with_format = getattr(torch_npu, "empty_with_format", None)
    if callable(empty_with_format):
        return empty_with_format(
            shape,
            dtype=left.dtype,
            device=left.device,
            acl_format=ACL_FORMAT_ND,
        )
    return torch.empty(shape, dtype=left.dtype, device=left.device)


def _sequence_concat_without_cat(left: Any, right: Any) -> Any:
    """Concatenate sequence tensors through copies into one known-format buffer."""
    if left.ndim != SEQUENCE_NDIM or right.ndim != SEQUENCE_NDIM:
        raise RuntimeError(
            "Draft attention K/V tensors must be rank 3, got "
            f"{tuple(left.shape)} and {tuple(right.shape)}"
        )
    if left.shape[0] != right.shape[0] or left.shape[2] != right.shape[2]:
        raise RuntimeError(
            "Draft attention K/V tensors disagree outside the sequence axis: "
            f"{tuple(left.shape)} and {tuple(right.shape)}"
        )

    left_length = left.shape[1]
    output = _empty_nd(
        left, (left.shape[0], left_length + right.shape[1], left.shape[2])
    )
    output.narrow(1, 0, left_length).copy_(left)
    output.narrow(1, left_length, right.shape[1]).copy_(right)
    return output


def _mla_concat_without_cat(tensors: Any, dim: int = 0) -> Any:
    """Copy MLA context, RoPE halves and head components into ND buffers."""
    left = tensors[0]
    dim %= left.ndim
    shape = list(left.shape)
    shape[dim] = sum(tensor.shape[dim] for tensor in tensors)
    output = _empty_nd(left, tuple(shape))
    offset = 0
    for tensor in tensors:
        output.narrow(dim, offset, tensor.shape[dim]).copy_(tensor)
        offset += tensor.shape[dim]
    return output


def _npu_safe_dflash_attention_forward(
    self: Any,
    hidden_states: Any,
    target_hidden: Any,
    position_embeddings: Any,
    attention_mask: Any,
    past_key_values: Any = None,
    cache_position: Any = None,
    **kwargs: Any,
):
    """Equivalent DFlash attention forward with K/V cat replaced by copies."""
    from speculators.models.dflash import model_definitions as definitions

    batch_size, query_length = hidden_states.shape[:-1]
    context_length = target_hidden.shape[1]

    query = self.q_proj(hidden_states)
    query = query.view(batch_size, query_length, -1, self.head_dim)
    query = self.q_norm(query).transpose(1, 2)

    key_context = self.k_proj(target_hidden)
    key_noise = self.k_proj(hidden_states)
    value_context = self.v_proj(target_hidden)
    value_noise = self.v_proj(hidden_states)

    key = _sequence_concat_without_cat(key_context, key_noise).view(
        batch_size,
        context_length + query_length,
        -1,
        self.head_dim,
    )
    value = _sequence_concat_without_cat(value_context, value_noise).view(
        batch_size,
        context_length + query_length,
        -1,
        self.head_dim,
    )

    key = self.k_norm(key).transpose(1, 2)
    value = value.transpose(1, 2)
    cos, sin = position_embeddings
    query, key = definitions.apply_rotary_pos_emb(query, key, cos, sin)
    if past_key_values is not None:
        cache_kwargs = {
            "sin": sin,
            "cos": cos,
            "cache_position": cache_position,
        }
        key, value = past_key_values.update(
            key,
            value,
            self.layer_idx,
            cache_kwargs,
        )

    attention_function = definitions.eager_attention_forward
    implementation = self.config._attn_implementation
    if implementation is not None and implementation != "eager":
        attention_function = definitions.ALL_ATTENTION_FUNCTIONS[implementation]

    attention_output, attention_weights = attention_function(
        self,
        query,
        key,
        value,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attention_output = attention_output.reshape(
        batch_size,
        query_length,
        -1,
    )
    attention_output = self.o_proj(attention_output)
    return attention_output, attention_weights


def install_draft_attention_cat_compatibility(draft_model: Any) -> int:
    """Support GQA/MLA draft layers without replacing MLA with a GQA forward."""
    existing = getattr(draft_model, "_dspark_npu_attention_patch_count", None)
    if existing is not None:
        return existing

    patched = 0
    for _module_name, module in draft_model.named_modules():
        if type(module).__name__ == "Qwen3MLAAttention":
            if not hasattr(module, "concat_tensors"):
                raise RuntimeError(
                    "MLA NPU evaluation requires updated speculators code"
                )
            module.concat_tensors = _mla_concat_without_cat
        elif type(module).__name__ == "Qwen3DFlashAttention":
            module.forward = MethodType(_npu_safe_dflash_attention_forward, module)
        else:
            continue
        patched += 1

    if patched == 0:
        raise RuntimeError(
            "Could not find Qwen3DFlashAttention/Qwen3MLAAttention modules "
            "for NPU-safe "
            "concatenation."
        )

    draft_model._dspark_npu_attention_patch_count = patched
    return patched
