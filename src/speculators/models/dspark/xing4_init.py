"""Report the source of Xing4 draft weights before training state restoration."""

import logging

import torch

from speculators.models.dspark.xing4 import DENSE_IDS, Xing4MoE
from speculators.utils.loading import is_config_only_dir, load_model_layers

logger = logging.getLogger(__name__)


def _compare(path, tensors):
    """Re-read one layer at a time and compare in the destination dtype."""
    source = load_model_layers(list(tensors), path)
    for key, actual in tensors.items():
        expected = source[key]
        if actual.shape != expected.shape:
            raise ValueError(f"Xing4 init shape mismatch for {key}")
        # Bound temporary memory for large embeddings and output projections.
        for a, source_chunk in zip(
            actual.reshape(-1).split(1 << 20),
            expected.reshape(-1).split(1 << 20),
            strict=True,
        ):
            b = source_chunk.to(a)
            if not torch.equal(a, b):
                diff = (a.float() - b.float()).abs().max().item()
                raise ValueError(
                    f"Xing4 init mismatch for {key}, chunk max_abs_diff={diff}"
                )
    return "max_abs_diff=0.0"


def _log_shared(model, path, verify, fresh):
    keys = model.verifier_weight_keys
    head = "lm_head.weight" if "lm_head.weight" in keys else "embed_tokens.weight"
    sources = {
        "embed_tokens": "embed_tokens.weight",
        "lm_head": head,
        "verifier_lm_head": head,
        "verifier_norm": "model.norm.weight",
    }
    if fresh:
        sources["backbone.norm"] = "model.norm.weight"
    for name, key in sources.items():
        weight = model.get_submodule(name).weight
        if key not in keys:
            logger.warning("Xing4 init %s uses default values, missing %s", name, key)
            if verify:
                raise ValueError(f"Xing4 init cannot verify missing {key}")
            continue
        actual_key = keys[key]
        if key == "model.norm.weight" and ".layers." in actual_key:
            logger.warning("Xing4 init unexpected final norm source %s", actual_key)
            if verify:
                raise ValueError(f"Unexpected final norm source {actual_key}")
        result = _compare(path, {actual_key: weight}) if verify else ""
        logger.info(
            "Xing4 init %s <- %s frozen=%s %s",
            name,
            actual_key,
            not weight.requires_grad,
            result,
        )


@torch.no_grad()
def log_xing4_init(model, checkpoint, *, verify):
    """Report only freshly imported layers as initialized from the verifier."""
    ids = model.config.xing4_init_layer_ids
    path = model.config.speculators_config.verifier.name_or_path
    fresh = not checkpoint or is_config_only_dir(checkpoint)
    imported = (
        len(ids)
        if fresh
        else (len(DENSE_IDS) if getattr(model, "xing4_prepended_dense", False) else 0)
    )
    logger.info("Xing4 init verifier=%s", path)
    logger.info(
        "Xing4 init depth=%d HS=%s source_ids=%s verify=%s",
        len(ids),
        model.target_layer_ids,
        ids,
        verify,
    )
    if not fresh:
        logger.info("Xing4 init draft checkpoint=%s", checkpoint)
    _log_shared(model, path, verify, fresh)
    total = 0
    for dst, (layer, src) in enumerate(zip(model.layers, ids, strict=True)):
        kind = "MoE" if isinstance(layer.mlp, Xing4MoE) else "Dense"
        trainable = all(p.requires_grad for p in layer.parameters())
        if dst >= imported:
            logger.info(
                "Xing4 init draft[%d] <- checkpoint[%d] %s trainable=%s",
                dst,
                dst - imported,
                kind,
                trainable,
            )
            continue
        tensors = {f"model.layers.{src}.{k}": v for k, v in layer.state_dict().items()}
        result = _compare(path, tensors) if verify else "strict=True"
        total += len(tensors)
        logger.info(
            "Xing4 init draft[%d] <- verifier[%d] %s tensors=%d trainable=%s %s",
            dst,
            src,
            kind,
            len(tensors),
            trainable,
            result,
        )
    for name in (
        "backbone.fc",
        "backbone.hidden_norm",
        "markov_head",
        "confidence_head",
    ):
        module = (
            getattr(model, name, None) if "." not in name else model.get_submodule(name)
        )
        source = "new" if fresh else "checkpoint"
        logger.info(
            "Xing4 init %s=%s", name, source if module is not None else "disabled"
        )
    logger.info(
        "Xing4 init decoder loaded=%d verified=%d",
        total,
        total if verify else 0,
    )
