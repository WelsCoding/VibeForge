"""Shared conditioning plumbing for the native prompt-weight engines.

Krea 2 and MOSS-Image express prompt weights as *token weight rows* that travel
with the conditioning tensor and are consumed by the attention layers. This
module owns the metadata keys, the batch bookkeeping and the weight policies, so
the samplers can find the rows without importing model backends, and so that the
weights can never leak into a model architecture that does not understand them.
"""

import math

import torch

#: ``(batch, sequence, 2)`` tensor: ``[..., 0]`` scales a token's value vector,
#: ``[..., 1]`` is an additive key-logit bias applied before the softmax.
TOKEN_WEIGHTS = "prompt_token_weights"
#: Whether at least one key bias is non-zero, so attention can skip mask work.
HAS_ATTENTION_BIAS = "prompt_has_attention_bias"
#: Which engine produced the weights (``krea2`` / ``moss``).
PROMPT_WEIGHT_ENGINE = "prompt_weight_engine"

#: Keys that must be cleared from ``transformer_options`` between batches,
#: otherwise the weights of one prompt would leak into the next one.
PROMPT_WEIGHT_KEYS: tuple[str, ...] = (TOKEN_WEIGHTS, HAS_ATTENTION_BIAS, PROMPT_WEIGHT_ENGINE)

#: Attention-bias mapping per engine, following the reference implementations:
#: - ``krea2``: weights above 1 add ``2 * (weight - 1)``; everything else is
#:   applied by scaling the value vector.
#: - ``moss``: every positive weight adds ``2 * (weight - 1)`` (or ``log(weight)``
#:   when using the ``log`` mapping); only zero and negative weights scale values.
WEIGHT_POLICIES: dict[str, dict] = {
    "krea2": {"bias_from": 1.0, "strength": 1.0, "mapping": "linear"},
    "moss": {"bias_from": 0.0, "strength": 1.0, "mapping": "linear"},
}


def neutral_weights(sequence_length: int) -> torch.Tensor:
    """Return neutral ``(sequence, 2)`` rows: value multiplier 1, key bias 0."""
    weights = torch.ones((sequence_length, 2), dtype=torch.float32)
    weights[:, 1] = 0.0
    return weights


def bias_for(weight: float, mapping: str, strength: float) -> float:
    """Convert a positive phrase weight into an additive attention-logit bias."""
    raw = math.log(weight) if mapping == "log" else 2.0 * (weight - 1.0)
    return strength * raw


def scale_for(weight: float, strength: float) -> float:
    """Convert a non-positive phrase weight into a value-vector multiplier."""
    return 1.0 + strength * (weight - 1.0)


def apply_weights(weights: torch.Tensor, rows: list[dict[int, float]], engine: str = "moss", mapping: str | None = None, strength: float | None = None) -> torch.Tensor:
    """Write per-position phrase weights into a ``(sequence, 2)`` tensor in place."""
    policy = WEIGHT_POLICIES[engine]
    mapping = policy["mapping"] if mapping is None else mapping
    strength = policy["strength"] if strength is None else strength
    sequence_length = weights.shape[0]

    for row in rows:
        for position, weight in row.items():
            if weight == 1.0 or not 0 <= position < sequence_length:
                continue

            if weight > policy["bias_from"] or (weight == policy["bias_from"] and policy["bias_from"] > 0.0):
                weights[position, 1] = bias_for(weight, mapping, strength)
            else:
                weights[position, 0] = scale_for(weight, strength)

    return weights


def build_token_weights(rows: list[dict[int, float]], sequence_length: int, engine: str = "moss", mapping: str | None = None, strength: float | None = None) -> torch.Tensor:
    """Turn per-position weights into a neutral-padded ``(sequence, 2)`` tensor."""
    return apply_weights(neutral_weights(sequence_length), rows, engine=engine, mapping=mapping, strength=strength)


def has_attention_bias(weights: torch.Tensor) -> bool:
    """Whether any row requests an additive key bias."""
    return bool((weights[..., 1] != 0.0).any().item())


def pad_rows(weights: torch.Tensor, sequence_length: int, offset: int = 0) -> torch.Tensor:
    """Grow ``weights`` to ``sequence_length`` rows, inserting ``offset`` neutral
    rows before the weighted ones.

    Reference images are encoded as extra rows that precede the prompt inside the
    conditioning tensor; the prompt rows are therefore shifted to the right.
    """
    current = weights.shape[0]
    if sequence_length == current + offset:
        if offset == 0:
            return weights
        return torch.cat((neutral_weights(offset), weights), dim=0)

    if sequence_length < current + offset:
        return weights[: max(0, sequence_length - offset)]

    tail = sequence_length - current - offset
    parts = [weights]
    if offset > 0:
        parts.insert(0, neutral_weights(offset))
    if tail > 0:
        parts.append(neutral_weights(tail))
    return torch.cat(parts, dim=0)
