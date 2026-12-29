import pytest
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

from speculators.models.dflash import DFlashSpeculatorConfig
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.dspark import DSparkDraftModel, DSparkSpeculatorConfig
from tests.unit.models.test_dflash_family_contracts import make_contract_model


def _tiny_model(sample_from_anchor: bool) -> DFlashDraftModel:
    tl_config = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=64,
        _attn_implementation="eager",  # type: ignore[call-arg]
    )
    config = DFlashSpeculatorConfig(
        transformer_layer_config=tl_config,
        draft_vocab_size=64,
        block_size=4,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        sample_from_anchor=sample_from_anchor,
    )
    model = DFlashDraftModel(config)
    torch.nn.init.normal_(model.verifier_lm_head.weight)
    torch.nn.init.ones_(model.verifier_norm.weight)
    return model.eval()


@pytest.mark.parametrize("max_anchors", [5, 16])
@pytest.mark.parametrize("sample_from_anchor", [False, True])
def test_targets_match_full_sequence_roll(sample_from_anchor, max_anchors):
    torch.manual_seed(0)
    model = _tiny_model(sample_from_anchor)
    seq_len = 32
    hidden_states = torch.randn(1, seq_len, 2 * 16)
    verifier_last_hidden_states = torch.randn(1, seq_len, 16)
    input_ids = torch.randint(0, 64, (1, seq_len))
    loss_mask = torch.ones(1, seq_len)
    document_ids = torch.zeros(1, seq_len, dtype=torch.long)

    with torch.no_grad():
        _, layout = model.prepare_backbone_inputs(
            hidden_states,
            input_ids,
            loss_mask,
            document_ids,
            max_anchors=max_anchors,
        )

        anchored_block_indices = layout.block_positions
        targets = model._build_targets(
            verifier_last_hidden_states, anchored_block_indices
        )

        full_logits = model.verifier_lm_head(
            model.verifier_norm(verifier_last_hidden_states)
        )
        if not sample_from_anchor:
            full_logits = torch.roll(full_logits, 1, dims=1)
        expected = full_logits[:, anchored_block_indices]

    torch.testing.assert_close(targets, expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize(
    ("sample_from_anchor", "expected"),
    [(False, [0, 1, 0, 0]), (True, [1, 0, 0, 0])],
)
def test_draft_block_masks_targets_across_document_boundaries(
    sample_from_anchor, expected
):
    model = make_contract_model("dspark", sample_from_anchor)
    docs = torch.tensor([[0] * 6 + [1] * 6])
    # Select every eligible anchor. Position 4 is two slots from the boundary.
    _, layout = model.prepare_backbone_inputs(
        torch.randn(1, 12, 32),
        torch.zeros(1, 12, dtype=torch.long),
        torch.ones(1, 12),
        docs,
        max_anchors=8,
    )
    torch.testing.assert_close(
        layout.loss_mask.view(-1, 4)[layout.anchor_positions == 4],
        torch.tensor([expected], dtype=torch.float32),
    )


def test_mtp_anchor_fusion_alignment_and_identity():
    model = make_contract_model("dspark", True)
    docs = torch.tensor([[0] * 5 + [1] * 7])
    ids = torch.arange(12).view(1, -1)
    states = torch.randn(1, 12, 16)
    args = (torch.randn(1, 12, 32), ids, torch.ones(1, 12), docs)
    baseline, _ = model.prepare_backbone_inputs(*args, max_anchors=8)
    model.enable_mtp_anchor_fusion()

    def prepare(h):
        inputs, layout = model.prepare_backbone_inputs(
            *args, max_anchors=8, verifier_last_hidden_states=h
        )
        torch.testing.assert_close(layout.anchor_positions, torch.arange(8))
        return inputs.token_embeddings

    torch.testing.assert_close(
        prepare(states), baseline.token_embeddings, rtol=0, atol=0
    )
    fusion = model.anchor_fusion
    with torch.no_grad():
        fusion.eh_proj.weight[:, 16:].copy_(torch.eye(16))
    actual = prepare(states)
    expected = baseline.token_embeddings.clone()
    valid = torch.tensor([1, 2, 3, 4, 6, 7])
    expected[:, valid * 4] += fusion.hnorm(model.verifier_norm(states[:, valid - 1]))
    torch.testing.assert_close(actual, expected)
    # Modifying target and future states cannot change anchor 3 or earlier.
    changed = states.clone()
    changed[:, 3:] *= -1
    torch.testing.assert_close(prepare(changed)[:, :16], actual[:, :16])
    with pytest.raises(ValueError, match="full-sequence"):
        prepare(states[:, :6])


def test_mtp_anchor_fusion_requires_anchor_sampling():
    model = make_contract_model("dspark", False)
    with pytest.raises(ValueError, match="sample_from_anchor"):
        model.enable_mtp_anchor_fusion()


def test_mtp_anchor_b7_gqa_swa_training():
    torch.manual_seed(42)
    cfg = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
        use_sliding_window=True,
        sliding_window=12,
        layer_types=["sliding_attention"] * 2,
        _attn_implementation="sdpa",
    )
    model = DSparkDraftModel(
        DSparkSpeculatorConfig(
            transformer_layer_config=cfg,
            draft_vocab_size=32,
            block_size=7,
            aux_hidden_state_layer_ids=[0, 1],
            mask_token_id=0,
            markov_rank=4,
            mtp_anchor_fusion=True,
            sliding_window_non_causal=False,
        )
    )
    # Normally loaded from the verifier checkpoint (NaN sentinels at construction).
    torch.nn.init.normal_(model.embed_tokens.weight)
    torch.nn.init.normal_(model.verifier_lm_head.weight)
    model.lm_head.load_state_dict(model.verifier_lm_head.state_dict())
    assert model.uses_sliding_window_attn
    batch = (
        torch.randn(1, 24, 32),
        torch.randint(0, 32, (1, 24)),
        torch.ones(1, 24),
        torch.randn(1, 24, 16),
        torch.zeros(1, 24, dtype=torch.long),
    )
    kwargs, _ = model.get_trainer_kwargs(
        loss_fn='{"ce": 0.1, "tv": 0.9}',
        loss_implementation="eager",
        max_anchors=4,
        dflash_decay_gamma=6.0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-5)
    for _ in range(2):
        optimizer.zero_grad()
        _, loss, metrics = model(*batch, **kwargs)
        assert torch.isfinite(loss)
        assert metrics["position_6_acc_total"] == 4
        loss.backward()
        optimizer.step()
    for param in model.anchor_fusion.parameters():
        assert torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() > 0
    assert model.verifier_norm.weight.grad is None
