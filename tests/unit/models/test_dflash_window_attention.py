"""Check the NPU window path on CPU against dense, globally masked attention."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch.nn.attention.flex_attention import create_mask

from speculators.models.attention import _attention_tile, _npu_packed_attention
from speculators.models.dflash.attention import (
    AnchorWindowMask,
    create_anchor_block_mask_mod,
)


@pytest.mark.parametrize("window", [1, 4, 16])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize(("width", "kv_heads"), [(8, 1), (64, 2)])
def test_window_tiles_match_dense_outputs_and_gradients(
    monkeypatch, window, causal, width, kv_heads
):
    torch.manual_seed(92)
    # Includes overlapping windows, a document boundary, and two padded anchors.
    docs = torch.tensor([0] * 64 + [1] * 52 + [-1] * 12)
    anchors = torch.tensor([3, 55, 62, 65, 68, 78, 105, 0, 0])
    block = 7
    mask, q_len, kv_len = create_anchor_block_mask_mod(
        docs, len(docs), anchors, block, causal, window
    )
    plan = AnchorWindowMask(mask, anchors, len(docs), block, window)
    # Simulate the strided views from split projections before packing each tile.
    inputs = [
        torch.randn(1, length, heads, 2 * width)[..., :width]
        .transpose(1, 2)
        .requires_grad_()
        for heads, length in ((2, q_len), (kv_heads, kv_len), (kv_heads, kv_len))
    ]
    dense_mask = create_mask(mask, None, None, q_len, kv_len, device="cpu")[0, 0]
    scale = 12**-0.5
    q_full, k_full, v_full = inputs
    expected = _attention_tile(q_full, k_full, v_full, dense_mask, scale)
    calls = []

    def fused(q, k, v, heads, layout, *, atten_mask, scale, **_kwargs):
        assert layout == "BNSD"
        assert heads == q.size(1)
        assert q.size(2) % 16 == 0
        assert k.size(2) % 16 == 0
        assert k.size(2) < kv_len
        assert (~atten_mask).any(dim=-1).all()
        calls.append(k.size(2))
        return (_attention_tile(q, k, v, ~atten_mask, scale),)

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_fusion_attention=fused)
    )
    actual = _npu_packed_attention(*inputs, plan, scale)
    assert bool(calls) == (width == 64)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, inputs, grad)
    expected_grads = torch.autograd.grad(expected, inputs, grad)
    for got, want in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)


def test_long_context_has_bounded_kv_tiles():
    length, window, block = 131072, 4096, 7
    anchors = torch.arange(0, length, 128)
    mask, q_len, kv_len = create_anchor_block_mask_mod(
        torch.zeros(length, dtype=torch.long), length, anchors, block, True, window
    )
    plan = AnchorWindowMask(mask, anchors, length, block, window)
    rows = 0
    for tile in plan.tiles:
        count = tile.query_end - tile.query_start
        rows += count
        assert count + tile.context_end - tile.context_start <= window * 3 // 2 + 128
    assert rows == q_len
    # Reject a local layout if the SP exchange ever gets bypassed.
    q = torch.empty(1, 1, q_len // 2, 1)
    kv = torch.empty(1, 1, kv_len // 2, 1)
    with pytest.raises(ValueError, match="global context"):
        _npu_packed_attention(q, kv, kv, plan, None)
