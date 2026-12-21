"""Xing4 layers adapted from the user-provided checkpoint model definition.

Retain native parameter names, expert routing, mHC and YaRN. DSpark supplies a
separate verifier context for MLA keys/values and an explicit anchor-window mask.
"""

import math
from typing import Optional

import torch
from torch import nn
from torch.distributed.fsdp import FSDPModule
from torch.nn import functional
from transformers import AutoConfig, PretrainedConfig
from transformers.activations import ACT2FN
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.utils.generic import maybe_autocast


class Xing4DraftConfig(PretrainedConfig):
    model_type = "speculators_xing4_decoder"

    attribute_map = {
        "num_local_experts": "n_routed_experts",
        "num_mtp_layers": "num_nextn_predict_layers",
    }

    def __init__(
        self,
        *,
        vocab_size=131072,
        hidden_size=3584,
        intermediate_size=9216,
        moe_intermediate_size=1024,
        num_hidden_layers=40,
        num_nextn_predict_layers=1,
        num_attention_heads=32,
        num_key_value_heads=32,
        n_shared_experts=1,
        n_routed_experts=64,
        ep_size=1,
        routed_scaling_factor=2.0,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_rope_head_dim=64,
        v_head_dim=128,
        qk_nope_head_dim=128,
        topk_method="noaux_tc",
        n_group=8,
        topk_group=4,
        num_experts_per_tok=4,
        moe_layer_freq=1,
        first_k_dense_replace=2,
        norm_topk_prob=True,
        scoring_func="sigmoid",
        hidden_act="silu",
        max_position_embeddings=4096,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=True,
        pad_token_id=None,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        rope_theta=10000.0,
        rope_scaling=None,
        rope_interleave=True,
        attention_bias=False,
        attention_dropout=0.0,
        hc_mult: int = 4,
        hc_sinkhorn_iters: int = 20,
        hc_eps: float = 1.0e-6,
        mhc_h_res_clamp_min=-30,
        mhc_h_res_clamp_max=30,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_nextn_predict_layers = num_nextn_predict_layers
        self.num_attention_heads = num_attention_heads
        self.n_shared_experts = n_shared_experts
        self.n_routed_experts = n_routed_experts
        self.ep_size = ep_size
        self.routed_scaling_factor = routed_scaling_factor
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.head_dim = self.qk_rope_head_dim
        self.topk_method = topk_method
        self.n_group = n_group
        self.topk_group = topk_group
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_layer_freq = moe_layer_freq
        self.first_k_dense_replace = first_k_dense_replace
        self.norm_topk_prob = norm_topk_prob
        self.scoring_func = scoring_func
        # for backward compatibility
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads

        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.hc_mult = hc_mult
        self.hc_sinkhorn_iters = hc_sinkhorn_iters
        self.hc_eps = hc_eps
        self.mhc_h_res_clamp_min = mhc_h_res_clamp_min
        self.mhc_h_res_clamp_max = mhc_h_res_clamp_max
        self.rope_interleave = rope_interleave
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


AutoConfig.register(Xing4DraftConfig.model_type, Xing4DraftConfig)


class Xing4RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        """
        Xing4RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Xing4UnweightedRMSNorm(nn.Module):
    def __init__(self, eps: float = 1.0e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (
            x.float()
            * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        ).to(x.dtype)


class _FloatBuffers(nn.Module):
    """Keep routing corrections and RoPE frequencies precise during bf16 export."""

    def _apply(self, fn, recurse=True):
        originals = dict(self.named_buffers(recurse=False))
        super()._apply(fn, recurse=recurse)
        for name, value in originals.items():
            converted = getattr(self, name)
            if converted.dtype != value.dtype and not value.is_meta:
                setattr(self, name, value.to(device=converted.device))
        return self


class Xing4RotaryEmbedding(_FloatBuffers):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config: Xing4DraftConfig, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn = self.compute_default_rope_parameters
        if self.rope_type != "default":
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)

    @staticmethod
    def compute_default_rope_parameters(
        config: Xing4DraftConfig | None = None,
        device: Optional["torch.device"] = None,
    ) -> tuple["torch.Tensor", float]:
        base = config.rope_parameters["rope_theta"]
        dim = (
            getattr(config, "head_dim", None)
            or config.hidden_size // config.num_attention_heads
        )

        attention_factor = 1.0  # Unused in this type of RoPE

        # Compute the inverse frequencies
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, dim, 2, dtype=torch.int64).to(
                    device=device, dtype=torch.float
                )
                / dim
            )
        )
        return inv_freq, attention_factor

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        inv_freq_expanded = (
            self.inv_freq[None, :, None]
            .float()
            .expand(position_ids.shape[0], -1, 1)
            .to(x.device)
        )
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = (
            x.device.type
            if isinstance(x.device.type, str) and x.device.type != "mps"
            else "cpu"
        )
        with maybe_autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (
                inv_freq_expanded.float() @ position_ids_expanded.float()
            ).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling
        return cos.float(), sin.float()


class Xing4MLP(nn.Module):
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = (
            config.intermediate_size if intermediate_size is None else intermediate_size
        )
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Xing4TopkRouter(_FloatBuffers):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_local_experts
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))
        self.routed_scaling_factor = config.routed_scaling_factor
        self.num_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.register_buffer(
            "e_score_correction_bias",
            torch.zeros(self.num_experts, dtype=torch.float32),
        )

    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, self.hidden_dim)
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            router_logits = functional.linear(
                hidden_states.float(), self.weight.float()
            )
        scores = router_logits.sigmoid()
        topk_indices = torch.topk(
            scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False
        ).indices
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights /= denominator
        topk_weights = topk_weights * self.routed_scaling_factor
        return router_logits, topk_weights, topk_indices


class Xing4MoE(nn.Module):
    """
    A mixed expert module containing shared experts.
    """

    def __init__(self, config: Xing4DraftConfig):
        super().__init__()
        self.config = config
        self.experts = nn.ModuleList(
            [
                Xing4MLP(config, intermediate_size=config.moe_intermediate_size)
                for i in range(config.n_routed_experts)
            ]
        )
        self.gate = Xing4TopkRouter(config)
        self.shared_experts = Xing4MLP(
            config=config,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
        )

    def moe(
        self,
        hidden_states: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        materialize_unused_grads: bool = False,
    ):
        unused = []
        final_hidden_states = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)
        expert_mask = torch.nn.functional.one_hot(
            topk_indices, num_classes=len(self.experts)
        )
        expert_mask = expert_mask.permute(2, 0, 1)

        for expert_idx in range(len(self.experts)):
            expert = self.experts[expert_idx]
            mask = expert_mask[expert_idx]
            token_indices, weight_indices = torch.where(mask)

            if token_indices.numel() > 0:
                expert_weights = topk_weights[token_indices, weight_indices]
                expert_input = hidden_states[token_indices]
                expert_output = expert(expert_input)
                weighted_output = expert_output * expert_weights.unsqueeze(-1)
                final_hidden_states.index_add_(0, token_indices, weighted_output)
            elif materialize_unused_grads and torch.is_grad_enabled():
                # FSDP2 packs only non-None gradients. Routing varies across ranks,
                # so even a locally idle expert needs a slot in reduce-scatter.
                # Touch one scalar per weight without running a dummy expert MLP.
                unused.extend(
                    p.reshape(-1)[0] for p in expert.parameters() if p.requires_grad
                )
        if unused:
            zero = torch.stack(unused).float().mul(0).sum()
            final_hidden_states = final_hidden_states + zero
        return final_hidden_states.type(hidden_states.dtype)

    def forward(
        self, hidden_states: torch.Tensor, *, materialize_unused_grads: bool = False
    ) -> torch.Tensor:
        residuals = hidden_states
        orig_shape = hidden_states.shape
        _, topk_weights, topk_indices = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        hidden_states = self.moe(
            hidden_states,
            topk_indices,
            topk_weights,
            materialize_unused_grads=materialize_unused_grads,
        ).view(*orig_shape)
        return hidden_states + self.shared_experts(residuals)


def rotate(x, cos, sin, interleave):
    """Xing4 reads interleaved channels and emits split halves."""
    dtype = x.dtype
    x = x.float()
    if interleave:
        first, second = x[..., ::2], x[..., 1::2]
    else:
        first, second = x.chunk(2, dim=-1)
    cos = cos[:, None, :, : first.size(-1)]
    sin = sin[:, None, :, : first.size(-1)]
    return torch.cat(
        (first * cos - second * sin, second * cos + first * sin), dim=-1
    ).to(dtype)


def yarn_get_mscale(scale=1, mscale=1):
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


class Xing4Attention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: Xing4DraftConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_key_value_groups = (
            config.num_attention_heads // config.num_key_value_heads
        )
        self.attention_dropout = config.attention_dropout
        self.num_heads = config.num_attention_heads

        self.q_lora_rank = config.q_lora_rank
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_head_dim = config.qk_head_dim

        self.is_causal = True
        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(
                config.hidden_size, self.num_heads * self.qk_head_dim, bias=False
            )
        else:
            self.q_a_proj = nn.Linear(
                config.hidden_size, config.q_lora_rank, bias=config.attention_bias
            )
            self.q_a_layernorm = Xing4RMSNorm(config.q_lora_rank)
            self.q_b_proj = nn.Linear(
                config.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False
            )

        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=config.attention_bias,
        )
        self.kv_a_layernorm = Xing4RMSNorm(self.kv_lora_rank)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )

        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )

        self.scaling = self.qk_head_dim ** (-0.5)
        if self.config.rope_parameters.get("rope_type", "default") != "default":
            mscale_all_dim = self.config.rope_parameters.get("mscale_all_dim", 0)
            scaling_factor = self.config.rope_parameters["factor"]
            if mscale_all_dim:
                mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
                self.scaling = self.scaling * mscale * mscale

    def forward(
        self, hidden_states, position_embeddings, attention_mask, target_hidden=None
    ):
        batch, queries, _ = hidden_states.shape
        kv_input = (
            hidden_states
            if target_hidden is None
            else torch.cat((target_hidden, hidden_states), dim=1)
        )
        keys = kv_input.size(1)
        if self.q_lora_rank is None:
            q = self.q_proj(hidden_states)
        else:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q = q.view(batch, queries, self.num_heads, self.qk_head_dim).transpose(1, 2)
        q_nope, q_rope = q.split((self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1)
        latent, k_rope = self.kv_a_proj_with_mqa(kv_input).split(
            (self.kv_lora_rank, self.qk_rope_head_dim), dim=-1
        )
        kv = self.kv_b_proj(self.kv_a_layernorm(latent)).view(
            batch, keys, self.num_heads, -1
        )
        k_nope, value = kv.transpose(1, 2).split(
            (self.qk_nope_head_dim, self.v_head_dim), dim=-1
        )
        interleave = self.config.rope_interleave
        cos, sin = position_embeddings
        # Only KV sees the context prefix.
        q_rope = rotate(q_rope, cos[:, -queries:], sin[:, -queries:], interleave)
        k_rope = rotate(k_rope.unsqueeze(1), cos, sin, interleave)
        query = torch.cat((q_nope, q_rope), dim=-1)
        key = torch.cat((k_nope, k_rope.expand(*k_nope.shape[:-1], -1)), dim=-1)
        # Some Ascend SDPA backends require equal Q/K and V dimensions.
        v = functional.pad(value, (0, self.qk_head_dim - self.v_head_dim))
        result = functional.scaled_dot_product_attention(
            query.contiguous(),
            key.contiguous(),
            v.contiguous(),
            attn_mask=attention_mask,
            is_causal=False,
            dropout_p=self.attention_dropout if self.training else 0.0,
            scale=self.scaling,
        )
        result = result[..., : self.v_head_dim].transpose(1, 2)
        return self.o_proj(result.reshape(batch, queries, -1))


class Xing4HyperConnection(nn.Module):
    def __init__(self, config: Xing4DraftConfig):
        super().__init__()
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.input_norm = Xing4UnweightedRMSNorm(eps=config.rms_norm_eps)
        mix = (2 + self.hc_mult) * self.hc_mult
        self.hc_fn = nn.Parameter(torch.zeros(mix, self.hc_mult * config.hidden_size))
        self.hc_base = nn.Parameter(torch.zeros(mix))
        self.hc_scale = nn.Parameter(torch.ones(3))
        self.mhc_h_res_clamp_max = config.mhc_h_res_clamp_max
        self.mhc_h_res_clamp_min = config.mhc_h_res_clamp_min

    def forward(
        self, hidden_streams: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ori_dtype = hidden_streams.dtype
        hc = self.hc_mult
        flat = self.input_norm(hidden_streams.flatten(start_dim=2).float())
        pre_w, post_w, comb_w = (
            functional.linear(flat.to(ori_dtype), self.hc_fn.to(ori_dtype))
            .float()
            .split([hc, hc, hc * hc], dim=-1)
        )
        pre_b, post_b, comb_b = self.hc_base.split([hc, hc, hc * hc])
        pre_scale, post_scale, comb_scale = self.hc_scale.unbind(0)
        pre = torch.sigmoid(pre_w * pre_scale + pre_b)
        post = 2 * torch.sigmoid(post_w * post_scale + post_b)
        comb_logits = comb_w.view(
            *comb_w.shape[:-1], hc, hc
        ) * comb_scale + comb_b.view(hc, hc)
        comb_logits = torch.clamp(
            comb_logits, min=self.mhc_h_res_clamp_min, max=self.mhc_h_res_clamp_max
        )
        comb_max = comb_logits.amax(dim=-1, keepdim=True)
        comb = torch.exp(comb_logits - comb_max)
        for _ in range(self.hc_sinkhorn_iters):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + self.hc_eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
        collapsed = (pre.unsqueeze(-1).to(ori_dtype) * hidden_streams).sum(dim=2)
        return post.to(ori_dtype), comb.to(ori_dtype), collapsed.to(ori_dtype)


class Xing4DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Xing4DraftConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = Xing4Attention(config=config, layer_idx=layer_idx)

        if layer_idx >= config.first_k_dense_replace:
            self.mlp = Xing4MoE(config)
        else:
            self.mlp = Xing4MLP(config)

        self.input_layernorm = Xing4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Xing4RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.attn_hc = Xing4HyperConnection(config)
        self.ffn_hc = Xing4HyperConnection(config)

    def forward(
        self, hidden_states, target_hidden, position_embeddings, attention_mask
    ):
        post, comb, collapsed = self.attn_hc(hidden_states)
        attention = self.self_attn(
            self.input_layernorm(collapsed),
            position_embeddings,
            attention_mask,
            target_hidden=target_hidden,
        )
        hidden_states = post.unsqueeze(-1) * attention.unsqueeze(-2) + torch.matmul(
            comb, hidden_states
        )
        post, comb, collapsed = self.ffn_hc(hidden_states)
        mlp_input = self.post_attention_layernorm(collapsed)
        if isinstance(self.mlp, Xing4MoE) and isinstance(self, FSDPModule):
            output = self.mlp(mlp_input, materialize_unused_grads=True)
        else:
            output = self.mlp(mlp_input)
        return post.unsqueeze(-1) * output.unsqueeze(-2) + torch.matmul(
            comb, hidden_states
        )


DENSE_IDS = [0, 1]
MOE_COUNT = 3
MIXED_COUNT = len(DENSE_IDS) + MOE_COUNT


def check_layout(ids: list[int], depth: int) -> None:
    moe = ids[-MOE_COUNT:]
    if (
        len(ids) not in (MOE_COUNT, MIXED_COUNT)
        or (len(ids) == MIXED_COUNT and ids[: len(DENSE_IDS)] != DENSE_IDS)
        or sorted(set(moe)) != moe
        or not all(len(DENSE_IDS) <= i < depth for i in moe)
    ):
        raise ValueError(
            "Expected three increasing Xing4 MoE layer IDs in [2, num_hidden_layers), "
            "optionally prefixed by 0 1"
        )


def xing4_config(path: str, ids: list[int], window: int) -> Xing4DraftConfig:
    raw, _ = PretrainedConfig.get_config_dict(path)
    if raw.pop("model_type", None) != "xing4_0":
        raise ValueError("--xing4-init-layer-ids requires an xing4_0 verifier")
    depth = raw["num_hidden_layers"]
    check_layout(ids, depth)
    for key in ("architectures", "auto_map", "model_type"):
        raw.pop(key, None)
    raw.update(
        num_hidden_layers=len(ids),
        verifier_depth=depth,
        sliding_window=window,
        use_cache=False,
        is_causal=True,
    )
    cfg = Xing4DraftConfig(**raw)
    if (
        cfg.first_k_dense_replace != len(DENSE_IDS)
        or cfg.moe_layer_freq != 1
        or cfg.ep_size != 1
        or cfg.scoring_func != "sigmoid"
        or cfg.topk_method != "noaux_tc"
        or cfg.n_group != 1
        or cfg.topk_group != 1
    ):
        raise ValueError("Unsupported Xing4 expert layout or routing configuration")
    return cfg


def load_layers(layers: nn.ModuleList, ids: list[int], path: str) -> None:
    from speculators.utils.loading import load_model_layers  # noqa: PLC0415

    for layer, idx in zip(layers, ids, strict=True):
        prefix = f"model.layers.{idx}."
        weights = load_model_layers([prefix + key for key in layer.state_dict()], path)
        layer.load_state_dict(
            {k.removeprefix(prefix): v for k, v in weights.items()}, strict=True
        )
        del weights


class Xing4Backbone(nn.Module):
    """DSpark context projection and Xing4 draft streams with causal SWA."""

    def __init__(self, cfg, ids, hs_count):
        super().__init__()
        check_layout(ids, cfg.verifier_depth)
        if cfg.num_hidden_layers != len(ids):
            raise ValueError("Xing4 depth differs from initialization layer count")
        self.layers = nn.ModuleList(Xing4DecoderLayer(cfg, i) for i in ids)
        self.sliding_window_indices = list(range(len(ids)))
        self.rotary_emb = Xing4RotaryEmbedding(cfg)
        self.fc = nn.Linear(hs_count * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.hidden_norm = Xing4RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.norm = Xing4RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.hc_mult = cfg.hc_mult

    def post_init(self):
        """Source weights are copied after the enclosing model initializes."""

    def forward(
        self,
        token_embeddings,
        target_hidden,
        position_ids,
        sliding_window_attn_mask,
        full_attn_mask=None,
        **_batch_metadata,  # Trainer tracks error_records outside the backbone.
    ):
        if sliding_window_attn_mask is None or full_attn_mask is not None:
            raise ValueError("Xing4 DSpark requires a sliding window mask")
        context = self.hidden_norm(self.fc(target_hidden))
        positions = self.rotary_emb(context, position_ids)
        streams = (
            token_embeddings.unsqueeze(2).expand(-1, -1, self.hc_mult, -1).contiguous()
        )
        for layer in self.layers:
            streams = layer(streams, context, positions, sliding_window_attn_mask)
        return self.norm(streams.mean(dim=2))
