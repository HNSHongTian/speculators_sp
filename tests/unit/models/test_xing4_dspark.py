import argparse
import json

import pytest
import torch
from safetensors.torch import save_file

from speculators.models.dspark.core import DSparkDraftModel
from speculators.models.dspark.xing4 import (
    Xing4DecoderLayer,
    Xing4MoE,
    check_layout,
    xing4_config,
)
from speculators.models.dspark.xing4_init import log_xing4_init
from speculators.train.cli import build_draft_model
from speculators.train.config.schema import TrainConfig


@pytest.fixture
def verifier(tmp_path, monkeypatch):
    raw = {
        "model_type": "xing4_0",
        "architectures": ["Xing4_0ForCausalLM"],
        "hidden_size": 16,
        "num_hidden_layers": 40,
        "intermediate_size": 24,
        "moe_intermediate_size": 8,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "n_group": 1,
        "topk_group": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "kv_lora_rank": 8,
        "q_lora_rank": 8,
        "qk_rope_head_dim": 4,
        "qk_nope_head_dim": 4,
        "v_head_dim": 4,
        "vocab_size": 32,
        "hc_sinkhorn_iters": 2,
    }
    (tmp_path / "config.json").write_text(json.dumps(raw))
    ids = [0, 1, 19, 28, 37]
    cfg = xing4_config(str(tmp_path), ids, 8)
    monkeypatch.setattr(
        "speculators.models.utils.get_verifier_config",
        lambda *a, **kw: argparse.Namespace(num_hidden_layers=40),
    )
    w = {
        "model.embed_tokens.weight": torch.randn(32, 16),
        "lm_head.weight": torch.randn(32, 16),
        "model.norm.weight": torch.ones(16),
    }
    for i in ids:
        for k, v in Xing4DecoderLayer(cfg, i).state_dict().items():
            w[f"model.layers.{i}.{k}"] = torch.randn_like(v) * 0.1
    save_file(w, tmp_path / "model.safetensors")
    return tmp_path, w


def build(path, ids, checkpoint=None, *, verify=False, fusion=False):
    argv = [
        "--verifier-name-or-path",
        str(path),
        "--data-path",
        str(path),
        "--save-path",
        str(path / "out"),
        "--speculator-type",
        "dspark",
        "--mask-token-id",
        "3",
        "--block-size",
        "3",
        "--markov-rank",
        "4",
        "--draft-attn-impl",
        "sdpa",
    ]
    if fusion:
        argv.append("--mtp-anchor-fusion")
    if verify:
        argv.append("--verify-xing4-init")
    if ids:
        argv.extend(["--xing4-init-layer-ids", *map(str, ids)])
    if checkpoint:
        argv.extend(["--from-pretrained", str(checkpoint)])
    args = argparse.Namespace(**TrainConfig.resolve(argv).flatten())
    return build_draft_model(args, DSparkDraftModel, None, None, 32)


def step(model):
    _, loss, _ = model(
        torch.randn(1, 24, 48),
        torch.randint(0, 32, (1, 24)),
        torch.ones(1, 24, dtype=torch.long),
        torch.randn(1, 24, 16),
        torch.zeros(1, 24, dtype=torch.long),
        max_anchors=3,
        error_records=0,  # Present even when every sample loaded successfully.
        loss_config=model.get_trainer_kwargs(
            loss_fn='{"ce": 0.1, "tv": 0.9}', loss_implementation="eager"
        )[0]["loss_config"],
    )
    assert torch.isfinite(loss)
    loss.backward()
    for p in [
        model.backbone.fc.weight,
        model.layers[0].self_attn.q_a_proj.weight,
        model.layers[-1].mlp.gate.weight,
    ]:
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert p.grad.abs().sum() > 0


@pytest.mark.parametrize("ids", [[19, 28, 37], [0, 1, 19, 28, 37]])
def test_init_and_train(verifier, ids):
    path, w = verifier
    model = build(path, ids)
    assert model.target_layer_ids == [19, 28, 37]
    for layer, i in zip(model.layers, ids, strict=True):
        assert isinstance(layer.mlp, Xing4MoE) == (i >= 2)
        assert all(p.requires_grad for p in layer.parameters())
        for k, v in layer.state_dict().items():
            torch.testing.assert_close(v, w[f"model.layers.{i}.{k}"])
    for name, key in [
        ("embed_tokens", "model.embed_tokens.weight"),
        ("lm_head", "lm_head.weight"),
    ]:
        p = getattr(model, name).weight
        assert not p.requires_grad
        torch.testing.assert_close(p, w[key])
    step(model)


def test_expand_and_reload(verifier):
    path, w = verifier
    m = build(path, [19, 28, 37])
    with torch.no_grad():
        m.layers[0].mlp.gate.weight.add_(0.25)
    m.save_pretrained(path / "three")
    expanded = build(path, [0, 1, 19, 28, 37], path / "three")
    for i in range(2):
        for k, v in expanded.layers[i].state_dict().items():
            torch.testing.assert_close(v, w[f"model.layers.{i}.{k}"])
    for k, v in m.state_dict().items():
        if k.startswith("backbone.layers."):
            parts = k.split(".")
            parts[2] = str(int(parts[2]) + 2)
            k = ".".join(parts)
        torch.testing.assert_close(expanded.state_dict()[k], v)
    expanded.save_pretrained(path / "five")
    restored = build(path, None, path / "five")
    assert len(restored.layers) == 5
    for k, v in expanded.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[k], v)
    step(restored)


@pytest.mark.parametrize(
    "ids", [[1, 19, 28], [19, 19, 28], [19, 28, 40], [0, 2, 19, 28, 37], [19, 28]]
)
def test_bad_layout(ids):
    with pytest.raises(ValueError):
        check_layout(ids, 40)


def test_bf16_autocast(verifier):
    path, _ = verifier
    model = build(path, [19, 28, 37])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        step(model)


def test_missing_expert_fails(verifier):
    path, w = verifier
    del w["model.layers.19.mlp.experts.0.gate_proj.weight"]
    save_file(w, path / "model.safetensors")
    with pytest.raises(RuntimeError, match="gate_proj"):
        build(path, [19, 28, 37])


def test_bf16_export_buffers(verifier):
    path, _ = verifier
    model = build(path, [19, 28, 37])
    bias = model.layers[0].mlp.gate.e_score_correction_bias.clone()
    freqs = model.backbone.rotary_emb.inv_freq.clone()
    model.bfloat16()
    torch.testing.assert_close(bias, model.layers[0].mlp.gate.e_score_correction_bias)
    torch.testing.assert_close(freqs, model.backbone.rotary_emb.inv_freq)


def test_causal_window(verifier):
    path, _ = verifier
    model = build(path, [19, 28, 37])
    mask = model._create_attention_mask(
        torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]]),
        8,
        torch.tensor([4, 5]),
        torch.device("cpu"),
        sliding_window=3,
    ).squeeze()
    assert torch.where(mask[0])[0].tolist() == [3, 8]
    assert torch.where(mask[1])[0].tolist() == [3, 8, 9]
    assert torch.where(mask[2])[0].tolist() == [8, 9, 10]
    assert torch.where(mask[3])[0].tolist() == [3, 4, 11]


def test_fsdp_expert_grads_match_across_routes(verifier):
    path, _ = verifier
    moe = build(path, [19, 28, 37]).layers[0].mlp
    x = torch.randn(4, 16, requires_grad=True)
    weights = torch.full((4, 2), 0.5, requires_grad=True)
    layouts = []
    for routes in ([[0, 1]] * 4, [[1, 2], [2, 3]] * 2):
        ids = torch.tensor(routes)
        params = (x, weights, *moe.experts.parameters())
        ref = moe.moe(x, ids, weights)
        expected = torch.autograd.grad(ref.sum(), params, allow_unused=True)
        assert any(g is None for g in expected)
        actual = moe.moe(x, ids, weights, materialize_unused_grads=True)
        grads = torch.autograd.grad(actual.sum(), params)
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        for grad, original in zip(grads, expected, strict=True):
            target = torch.zeros_like(grad) if original is None else original
            torch.testing.assert_close(grad, target, rtol=0, atol=0)
        layouts.append([g.shape for g in grads])
    assert layouts[0] == layouts[1]


def test_init_log_and_verify(verifier, caplog, monkeypatch):
    path, _ = verifier
    caplog.set_level("INFO", logger="speculators.models.dspark.xing4_init")
    model = build(path, [19, 28, 37], verify=True)
    assert "draft[0] <- verifier[19] MoE" in caplog.text
    assert "max_abs_diff=0.0" in caplog.text
    assert "embed_tokens <- model.embed_tokens.weight frozen=True" in caplog.text
    assert "loaded=96 verified=96" in caplog.text
    model.save_pretrained(path / "three")
    caplog.clear()
    build(path, [0, 1, 19, 28, 37], path / "three", verify=True)
    assert "draft[0] <- verifier[0] Dense" in caplog.text
    assert "draft[2] <- checkpoint[0] MoE" in caplog.text
    assert "loaded=36 verified=36" in caplog.text
    caplog.clear()
    build(path, None, path / "three")
    assert "draft[0] <- checkpoint[0]" in caplog.text
    assert "loaded=0 verified=0" in caplog.text
    caplog.clear()
    monkeypatch.setattr("speculators.train.cli.get_rank", lambda: 1)
    build(path, [19, 28, 37], verify=True)
    assert "Xing4 init" not in caplog.text


def test_verify_rejects_modified_weight(verifier):
    path, _ = verifier
    model = build(path, [19, 28, 37])
    with torch.no_grad():
        model.layers[1].mlp.gate.weight.add_(0.5)
    with pytest.raises(ValueError, match=r"model.layers.28.mlp.gate.weight"):
        log_xing4_init(model, None, verify=True)


def test_xing4_default_log_reports_fallback(verifier, caplog):
    path, w = verifier
    del w["model.norm.weight"]
    save_file(w, path / "model.safetensors")
    caplog.set_level("INFO", logger="speculators.models.dspark.xing4_init")
    build(path, [19, 28, 37])
    assert "unexpected final norm source model.layers." in caplog.text
    assert "loaded=96 verified=0" in caplog.text
    assert "max_abs_diff" not in caplog.text
    with pytest.raises(ValueError, match="Unexpected final norm source"):
        build(path, [19, 28, 37], verify=True)


def test_mtp_anchor_fusion_checkpoint(verifier):
    path, _ = verifier
    ids = [19, 28, 37]
    baseline = build(path, ids)
    baseline.save_pretrained(path / "base")
    model = build(path, None, path / "base", fusion=True)
    assert model.config.mtp_anchor_fusion
    proj = model.anchor_fusion.eh_proj.weight
    assert torch.count_nonzero(proj) == 0
    step(model)
    assert torch.isfinite(proj.grad).all()
    assert proj.grad.abs().sum() > 0
    torch.optim.SGD(model.parameters(), lr=0.01).step()
    model.save_pretrained(path / "fused")
    restored = build(path, None, path / "fused")
    torch.testing.assert_close(restored.anchor_fusion.eh_proj.weight, proj)
    step(restored)
    for param in restored.anchor_fusion.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
    fresh = build(path, ids, fusion=True)
    assert torch.count_nonzero(fresh.anchor_fusion.eh_proj.weight) == 0
