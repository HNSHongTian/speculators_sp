"""Loss and metrics for the DSpark draft model.

loss = compound_loss(logits, targets) + conf_alpha * BCE(confidence, accept_rate)

The confidence target ``accept_rate = sum_v min(q_v, p_v) = 1 - d_TV`` is the
analytical acceptance rate (the overlap ``tv_loss`` already computes).

Two acceptance lengths are reported, both counting the verifier's bonus token:
``accept_len`` from that analytical rate (acceptance under rejection sampling)
and ``eal`` from greedy argmax matches (acceptance at temperature 0, and the
value comparable across the DFlash family).
"""

import math
from collections.abc import Callable
from functools import lru_cache, partial

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from speculators.losses import (
    LossConfig,
    compound_loss,
    dflash_loss_decay,
)
from speculators.losses.utils import reduce_masked_loss
from speculators.models.dflash.utils import block_positions_and_loss_decay
from speculators.models.metrics import (
    compute_analytical_block_acceptance,
    compute_base_metrics,
)

__all__ = [
    "compute_metrics",
]


def _masked_decayed_mean(
    elementwise: torch.Tensor,  # [1, T]
    loss_mask: torch.Tensor,  # [1, T]
    pos_idx: torch.Tensor,  # [1, T]
    decay_fn: Callable[..., torch.Tensor] | None,
) -> torch.Tensor:
    """Masked, optionally position-decayed mean of a precomputed per-position term."""
    loss_mask = loss_mask.to(elementwise.dtype)
    weighted = elementwise * loss_mask
    if decay_fn is not None:
        weighted = weighted * decay_fn(
            pos_idx.to(weighted.dtype), elementwise_loss=elementwise
        )
    return reduce_masked_loss(weighted, loss_mask)


def compute_confidence_loss_and_metrics(
    confidence_logits: torch.Tensor,
    accept_rate: torch.Tensor,
    accept_prefix: torch.Tensor,
    draft_mask: torch.Tensor,
    loss_mask: torch.Tensor,
    pos_idx: torch.Tensor,
    block_size: int,
    gamma: float,
    sample_from_anchor: bool,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Supervise the confidence head and measure its calibration."""
    metrics: dict[str, torch.Tensor] = {}
    c_star = accept_rate.detach().to(confidence_logits.dtype)
    bce = binary_cross_entropy_with_logits(
        confidence_logits, c_star, reduction="none"
    )  # [1, T]
    # D-PACE expects token CE, so keep the confidence BCE on fixed decay.
    confidence_decay_fn = partial(
        dflash_loss_decay, gamma=gamma, sample_from_anchor=sample_from_anchor
    )
    conf_loss = _masked_decayed_mean(bce, loss_mask, pos_idx, confidence_decay_fn)

    with torch.no_grad():
        mask_f = loss_mask.to(accept_rate.dtype)
        mask_total = mask_f.sum()
        conf_prob = confidence_logits.float().sigmoid()
        metrics["confidence_loss_sum"] = conf_loss.detach().clone()
        metrics["confidence_loss_total"] = torch.ones(
            (), device=confidence_logits.device
        )
        metrics["confidence_abs_error_sum"] = (
            (conf_prob - accept_rate).abs() * mask_f
        ).sum()
        metrics["confidence_abs_error_total"] = mask_total
        # Mean predicted vs. observed acceptance — a calibration sanity check.
        metrics["confidence_pred_mean_sum"] = (conf_prob * mask_f).sum()
        metrics["confidence_pred_mean_total"] = mask_total.clone()
        # Calibration of the cumulative acceptance product, which is what
        # dynamic draft-length thresholding consumes (signed pred - target).
        start_pos = 0 if sample_from_anchor else 1
        conf_prefix = (
            conf_prob.reshape(-1, block_size)[:, start_pos:] * draft_mask
        ).cumprod(dim=-1)
        metrics["confidence_cumprod_bias_sum"] = (
            (conf_prefix - accept_prefix) * draft_mask
        ).sum()
        metrics["confidence_cumprod_bias_total"] = draft_mask.sum()
    return conf_loss, metrics


def grouped_position_weights(
    sizes: list[int], weights: list[float], gammas: list[float] | None, gamma: float
) -> tuple[float, ...]:
    """Allocate the baseline full-block weight sum across contiguous groups."""
    mass = sum(math.exp(-i / gamma) for i in range(sum(sizes)))
    total = sum(weights)
    result = []
    for size, weight, decay in zip(
        sizes, weights, gammas or [gamma] * len(sizes), strict=True
    ):
        local = [math.exp(-i / decay) for i in range(size)]
        scale = mass * (weight / total) / sum(local)
        result.extend(scale * value for value in local)
    return tuple(result)


@lru_cache(maxsize=16)
def _weight_table(weights: tuple[float, ...], device: torch.device) -> torch.Tensor:
    """Avoid a host-to-device copy on every forward."""
    return torch.tensor(weights, dtype=torch.float32, device=device)


def compute_metrics(
    logits: torch.Tensor,  # [1, T, draft_vocab_size] (Markov-corrected)
    targets: torch.Tensor,  # [1, T, draft_vocab_size]
    confidence_logits: torch.Tensor | None,  # [1, T] or None
    loss_mask: torch.Tensor,  # [1, T]
    block_size: int,
    loss_config: LossConfig,
    gamma: float = 4.0,
    confidence_head_alpha: float = 1.0,
    per_position_loss_weight: str = "fixed-exp-decay",
    dpace_alpha: float = 0.5,
    sample_from_anchor: bool = True,
    grouped_weights: tuple[float, ...] | None = None,
) -> tuple[torch.Tensor, dict]:
    """Compute the DSpark loss and a metrics dict (``*_sum``/``*_total`` pairs)."""

    pos_idx, decay_fn = block_positions_and_loss_decay(
        loss_mask,
        block_size,
        gamma=gamma,
        per_position_loss_weight=per_position_loss_weight,
        dpace_alpha=dpace_alpha,
        sample_from_anchor=sample_from_anchor,
    )

    if per_position_loss_weight == "grouped":
        if (
            not sample_from_anchor
            or grouped_weights is None
            or len(grouped_weights) != block_size
        ):
            raise ValueError(
                "grouped loss requires sample_from_anchor=True "
                "and weights matching the model block size"
            )
        position_weights = _weight_table(grouped_weights, loss_mask.device)[pos_idx]

        def grouped_decay(_pos_idx, **_kwargs):
            return position_weights

        decay_fn = grouped_decay

    # With an all-fused config the TV behind accept_rate and both argmaxes
    # come from the loss's own kernel pass (TV as a metric-only term when the
    # loss does not use it); otherwise they are computed separately below.
    out = compound_loss(
        logits,
        targets,
        loss_mask,
        pos_idx,
        loss_config=loss_config,
        decay_fn=decay_fn,
        metric_terms=("tv",),
        with_ids=True,
    )
    loss = out.loss

    # Analytical per-position acceptance rate = distributional overlap
    # = 1 - TV; the fused kernel avoids the two full-vocab fp32 softmaxes.
    accept_rate = 1.0 - out.metric_terms["tv"]
    metrics, accept_prefix, draft_mask = compute_analytical_block_acceptance(
        accept_rate, loss_mask, block_size, sample_from_anchor
    )
    if confidence_logits is not None:
        conf_loss, confidence_metrics = compute_confidence_loss_and_metrics(
            confidence_logits,
            accept_rate,
            accept_prefix,
            draft_mask,
            loss_mask,
            pos_idx,
            block_size,
            gamma,
            sample_from_anchor,
        )
        loss = loss + confidence_head_alpha * conf_loss
        metrics.update(confidence_metrics)

    metrics.update(
        compute_base_metrics(
            loss,
            out.term_losses,
            out.pred_ids == out.target_ids,
            loss_mask,
            block_size,
            sample_from_anchor,
        )
    )
    return loss, metrics
