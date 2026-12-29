from typing import ClassVar

import torch
from transformers import PretrainedConfig

from speculators.losses import LossConfig, kl_div_loss, resolve_loss_config
from speculators.model import SpeculatorModel
from speculators.models.components import BackboneInputs, BlockLayout
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.dspark.config import DSparkSpeculatorConfig
from speculators.models.dspark.metrics import compute_metrics, grouped_position_weights
from speculators.models.dspark.model_definitions import ConfidenceHead, MarkovHead
from speculators.models.dspark.xing4 import (
    MOE_COUNT,
    Xing4Backbone,
    Xing4DecoderLayer,
    Xing4DraftConfig,
    Xing4RMSNorm,
    load_layers,
    xing4_config,
)

_DEFAULT_LOSS_CONFIG: LossConfig = {"kl_div": (kl_div_loss, 1.0)}

__all__ = [
    "DSparkDraftModel",
]


class MTPAnchorFusion(torch.nn.Module):
    """Residual MTP input projection. Only the anchor consumes this branch."""

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.enorm = Xing4RMSNorm(hidden_size, eps)
        self.hnorm = Xing4RMSNorm(hidden_size, eps)
        self.eh_proj = torch.nn.Linear(2 * hidden_size, hidden_size, bias=False)
        torch.nn.init.zeros_(self.eh_proj.weight)

    def forward(self, anchor, previous):
        features = torch.cat((self.enorm(anchor), self.hnorm(previous)), dim=-1)
        return anchor + self.eh_proj(features.to(self.eh_proj.weight.dtype)).to(
            anchor.dtype
        )


@SpeculatorModel.register("dspark")
class DSparkDraftModel(DFlashDraftModel):
    """DFlash backbone plus a Markov logit-bias head and a confidence head.

    After the base draft logits are produced, the Markov head biases position
    ``k`` using the previous block token and the confidence head predicts each
    position's acceptance probability. Everything else is inherited from DFlash.
    """

    config_class: ClassVar[type[DSparkSpeculatorConfig]] = DSparkSpeculatorConfig  # type: ignore[misc,assignment]

    def _make_backbone(self, config):
        if config.xing4_init_layer_ids is None:
            return super()._make_backbone(config)
        return Xing4Backbone(
            config.transformer_layer_config,
            config.xing4_init_layer_ids,
            len(self.target_layer_ids),
        )

    @torch.no_grad()
    def initialize_xing4(self):
        ids = self.config.xing4_init_layer_ids
        if ids is not None:
            load_layers(
                self.layers, ids, self.config.speculators_config.verifier.name_or_path
            )
            self.backbone.norm.weight.copy_(self.verifier_norm.weight)

    def prepend_xing4_dense(self, path, ids):
        """Expand a loaded three-MoE draft without replacing its trained tensors."""
        old = self.config.xing4_init_layer_ids
        if old is None or len(old) != MOE_COUNT or ids != [0, 1, *old]:
            raise ValueError(
                "Expansion requires 0 1 followed by the checkpoint's three MoE IDs"
            )
        cfg = self.config.transformer_layer_config
        source = xing4_config(path, ids, cfg.sliding_window)
        for key in (
            "hidden_size",
            "hc_mult",
            "qk_rope_head_dim",
            "qk_nope_head_dim",
            "num_attention_heads",
            "rope_parameters",
            "v_head_dim",
            "kv_lora_rank",
            "q_lora_rank",
            "intermediate_size",
            "rms_norm_eps",
        ):
            if getattr(source, key) != getattr(cfg, key):
                raise ValueError(f"Xing4 verifier mismatch for {key}")
        dense = torch.nn.ModuleList(Xing4DecoderLayer(cfg, i) for i in (0, 1))
        load_layers(dense, [0, 1], path)
        dense.to(self.backbone.fc.weight)
        self.backbone.layers = dense + self.layers
        self.backbone.sliding_window_indices = list(range(5))
        cfg.num_hidden_layers = 5
        self.config.xing4_init_layer_ids = ids
        self.xing4_prepended_dense = True

    def __init__(self, config: DSparkSpeculatorConfig) -> None:
        cfg = config.transformer_layer_config
        use_xing4 = config.xing4_init_layer_ids is not None
        if isinstance(cfg, Xing4DraftConfig) != use_xing4:
            raise ValueError(
                "Xing4 config and initialization layer IDs must be supplied together"
            )
        if use_xing4:
            if (
                getattr(cfg, "is_causal", True) is False
                or config.sliding_window_non_causal
                or config.draft_vocab_size
                not in (
                    None,
                    cfg.vocab_size,
                )
            ):
                raise ValueError("Xing4 requires causal SWA and full vocabulary")
            cfg._attn_implementation = "sdpa"  # noqa: SLF001

        super().__init__(config=config)

        hidden_size = config.transformer_layer_config.hidden_size
        if use_xing4:
            self.verifier_norm = Xing4RMSNorm(
                hidden_size, cfg.rms_norm_eps
            ).requires_grad_(False)

        self.markov_head: MarkovHead | None = None
        if config.markov_rank > 0:
            self.markov_head = MarkovHead(
                verifier_vocab_size=self.verifier_vocab_size,
                draft_vocab_size=self.draft_vocab_size,
                markov_rank=config.markov_rank,
                hidden_size=hidden_size,
                head_type=config.markov_head_type,
            )

        self.confidence_head: ConfidenceHead | None = None
        if config.enable_confidence_head:
            if config.confidence_head_with_markov and self.markov_head is None:
                raise ValueError(
                    "confidence_head_with_markov=True requires markov_rank > 0."
                )
            input_dim = hidden_size + (
                config.markov_rank if config.confidence_head_with_markov else 0
            )
            self.confidence_head = ConfidenceHead(input_dim)

        self.anchor_fusion: MTPAnchorFusion | None = None
        if config.mtp_anchor_fusion:
            self.enable_mtp_anchor_fusion()

    def enable_mtp_anchor_fusion(self) -> None:
        """Upgrade a loaded baseline without reinitializing a trained fusion."""
        if not self.config.sample_from_anchor:
            raise ValueError("MTP anchor fusion requires sample_from_anchor=True")
        if self.anchor_fusion is None:
            cfg = self.config.transformer_layer_config
            self.anchor_fusion = MTPAnchorFusion(cfg.hidden_size, cfg.rms_norm_eps).to(
                self.backbone.fc.weight
            )
            self.config.mtp_anchor_fusion = True

    @classmethod
    def from_training_args(
        cls,
        verifier_config: "PretrainedConfig",
        t2d: torch.Tensor | None = None,
        d2t: torch.Tensor | None = None,
        **kwargs,
    ) -> "DSparkDraftModel":
        """Create a DSpark model from training arguments (mirrors DFlash)."""
        enable_confidence_head_arg = kwargs.get("enable_confidence_head")
        confidence_head_with_markov_arg = kwargs.get("confidence_head_with_markov")
        config = DSparkSpeculatorConfig(
            **cls._build_base_config_kwargs("dspark", verifier_config, **kwargs),
            xing4_init_layer_ids=kwargs.get("xing4_init_layer_ids"),
            mtp_anchor_fusion=kwargs.get("mtp_anchor_fusion", False),
            markov_rank=kwargs.get("markov_rank", 256),
            markov_head_type=kwargs.get("markov_head_type", "vanilla"),
            enable_confidence_head=(
                True
                if enable_confidence_head_arg is None
                else enable_confidence_head_arg
            ),
            confidence_head_with_markov=(
                True
                if confidence_head_with_markov_arg is None
                else confidence_head_with_markov_arg
            ),
        )

        model = cls(config=config)
        model.load_vocab_mappings(t2d, d2t)
        model.load_verifier_weights()
        model.initialize_xing4()
        return model

    @staticmethod
    def get_trainer_kwargs(**kwargs) -> tuple[dict, dict]:
        """Resolve DSpark's compound loss from ``--loss-fn``."""
        implementation = kwargs.get("loss_implementation", "fused")
        loss_config = resolve_loss_config(kwargs["loss_fn"], implementation)
        gamma = kwargs.get("dflash_decay_gamma", 4.0)
        max_anchors = kwargs.get("max_anchors", 3072)
        confidence_head_alpha = kwargs.get("confidence_head_alpha", 1.0)
        per_position_loss_weight = kwargs.get(
            "per_position_loss_weight", "fixed-exp-decay"
        )
        dpace_alpha = kwargs.get("dpace_alpha", 0.5)
        shared = {
            "loss_config": loss_config,
            "gamma": gamma,
            "max_anchors": max_anchors,
            "confidence_head_alpha": confidence_head_alpha,
            "per_position_loss_weight": per_position_loss_weight,
            "dpace_alpha": dpace_alpha,
        }
        if per_position_loss_weight == "grouped":
            shared["grouped_weights"] = grouped_position_weights(
                kwargs["loss_group_sizes"],
                kwargs["loss_group_weights"],
                kwargs.get("loss_group_gammas"),
                gamma,
            )
        return dict(shared), dict(shared)

    def prepare_backbone_inputs(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        document_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        max_anchors: int = 512,
        *,
        verifier_last_hidden_states: torch.Tensor | None = None,
    ) -> tuple[BackboneInputs, BlockLayout]:
        inputs, layout = super().prepare_backbone_inputs(
            hidden_states, input_ids, loss_mask, document_ids, position_ids, max_anchors
        )
        if self.anchor_fusion is not None:
            if (
                verifier_last_hidden_states is None
                or verifier_last_hidden_states.shape[:2] != input_ids.shape
            ):
                raise ValueError(
                    "MTP anchor fusion requires full-sequence verifier states"
                )
            # DSpark shards auxiliary context under SP, but the verifier target
            # states and document IDs retain global sequence coordinates.
            a = layout.anchor_positions
            prev = (a - 1).clamp_min(0)
            docs = document_ids[:, a]
            valid = (a > 0) & (docs >= 0) & (document_ids[:, prev] == docs)
            # The state at a predicts the supervised token. Never feed it back.
            # The cache is pre-final-norm, just as in _build_targets.
            previous = verifier_last_hidden_states[:, prev].detach()
            previous = self.verifier_norm(previous.masked_fill(~valid.unsqueeze(-1), 0))
            tokens = inputs.token_embeddings
            anchor = tokens[:, :: self.block_size]
            fused = self.anchor_fusion(anchor, previous)
            updated = tokens.clone()
            updated[:, :: self.block_size] = torch.where(
                valid.unsqueeze(-1), fused, anchor
            )
            inputs = inputs._replace(token_embeddings=updated)

        # Each slot predicts its target token, which is one position later when
        # sampling from the anchor. Once a block reaches a non-target token,
        # later supervised spans must start from their own anchors.
        target_positions = layout.block_positions + int(layout.sample_from_anchor)
        target_prefix = (
            loss_mask[:, target_positions]
            .bool()
            .to(torch.float32)
            .reshape(-1, self.block_size)
            .cumprod(dim=1)
            .reshape_as(layout.loss_mask)
        )
        return inputs, layout._replace(
            loss_mask=layout.loss_mask * target_prefix.to(layout.loss_mask.dtype)
        )

    def forward(
        self,
        # [1, total_seq_len, num_target_layers * hidden_size]
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,  # [1, total_seq_len]
        loss_mask: torch.Tensor,  # [1, total_seq_len]
        verifier_last_hidden_states: torch.Tensor,  # [1, total_seq_len, hidden_size]
        document_ids: torch.Tensor,  # [1, total_seq_len]
        position_ids: torch.Tensor | None = None,  # [1, total_seq_len]
        loss_config: LossConfig | None = None,
        gamma: float = 4.0,
        max_anchors: int = 3072,
        confidence_head_alpha: float = 1.0,
        per_position_loss_weight: str = "fixed-exp-decay",
        dpace_alpha: float = 0.5,
        grouped_weights: tuple[float, ...] | None = None,
        **kwargs,
    ):
        return super().forward(
            hidden_states,
            input_ids,
            loss_mask,
            verifier_last_hidden_states,
            document_ids,
            position_ids,
            loss_config=loss_config,
            gamma=gamma,
            max_anchors=max_anchors,
            per_position_loss_weight=per_position_loss_weight,
            dpace_alpha=dpace_alpha,
            prepare_kwargs=(
                {"verifier_last_hidden_states": verifier_last_hidden_states}
                if self.anchor_fusion is not None
                else None
            ),
            loss_kwargs={
                "confidence_head_alpha": confidence_head_alpha,
                "grouped_weights": grouped_weights,
            },
            **kwargs,
        )

    def apply_training_correction(
        self, hidden, logits, _targets, layout, input_ids, _document_ids, **_kwargs
    ):
        # DSpark: add the Markov logit bias and predict per-position confidence.
        num_blocks = layout.anchor_positions.numel()
        block = self.block_size
        mask_tokens_size = num_blocks * block
        prev_token_ids = layout.predecessor_ids(input_ids)
        hidden_blocks = hidden.view(num_blocks, block, -1)
        prev_emb = None
        if self.markov_head is not None:
            prev_emb = self.markov_head.prev_embeddings(prev_token_ids)
            bias = self.markov_head.block_bias(
                prev_token_ids=prev_token_ids,
                hidden_states=hidden_blocks,
                prev_emb=prev_emb,
            )
            logits = (logits.view(num_blocks, block, -1) + bias).reshape_as(logits)

        confidence_logits = None

        if self.confidence_head is not None:
            # confidence_head_with_markov requires markov_rank > 0 (enforced in
            # __init__), so prev_emb is always set when the flag is on.
            if self.config.confidence_head_with_markov and prev_emb is not None:
                conf_features = torch.cat(
                    [hidden_blocks, prev_emb.to(hidden_blocks.dtype)],
                    dim=-1,
                )
            else:
                conf_features = hidden_blocks
            confidence_logits = self.confidence_head(conf_features).reshape(
                1, mask_tokens_size
            )
        return logits, confidence_logits

    def compute_loss_and_metrics(
        self,
        logits,
        targets,
        layout: BlockLayout,
        correction,
        *,
        loss_config: LossConfig | None,
        gamma: float,
        per_position_loss_weight: str,
        dpace_alpha: float,
        confidence_head_alpha=1.0,
        grouped_weights=None,
        **_kwargs,
    ):
        logits, confidence_logits = correction
        return compute_metrics(
            logits,
            targets,
            confidence_logits,
            layout.loss_mask,
            self.block_size,
            loss_config=loss_config or _DEFAULT_LOSS_CONFIG,
            gamma=gamma,
            confidence_head_alpha=confidence_head_alpha,
            per_position_loss_weight=per_position_loss_weight,
            dpace_alpha=dpace_alpha,
            sample_from_anchor=self.config.sample_from_anchor,
            grouped_weights=grouped_weights,
        )
