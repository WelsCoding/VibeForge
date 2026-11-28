import math

import torch

from backend.text_processing.prompt_conditioning import HAS_ATTENTION_BIAS, PROMPT_WEIGHT_ENGINE, PROMPT_WEIGHT_KEYS, TOKEN_WEIGHTS


def repeat_to_batch_size(tensor: torch.Tensor, batch_size: int) -> torch.Tensor:
    if tensor.shape[0] > batch_size:
        return tensor[:batch_size]
    elif tensor.shape[0] < batch_size:
        return tensor.repeat([math.ceil(batch_size / tensor.shape[0])] + [1] * (len(tensor.shape) - 1))[:batch_size]
    return tensor


class Condition:
    def __init__(self, cond):
        self.cond = cond

    def _copy_with(self, cond):
        return self.__class__(cond)

    def process_cond(self, batch_size, device, **kwargs):
        return self._copy_with(repeat_to_batch_size(self.cond, batch_size).to(device))

    def can_concat(self, other):
        if self.cond.shape != other.cond.shape:
            return False
        return True

    def concat(self, others):
        conds = [self.cond]
        for x in others:
            conds.append(x.cond)
        return torch.cat(conds)


class ConditionNoiseShape(Condition):
    def process_cond(self, batch_size, device, area, **kwargs):
        data = self.cond[:, :, area[2] : area[0] + area[2], area[3] : area[1] + area[3]]
        return self._copy_with(repeat_to_batch_size(data, batch_size).to(device))


class ConditionCrossAttn(Condition):
    pass


class ConditionTokenWeights(ConditionCrossAttn):
    """Per-token prompt weights follow the same batching rules as their text rows."""

    def process_cond(self, batch_size, device, **kwargs):
        # ``Condition`` keeps the conditioning tensor's leading singleton batch axis
        # (``(1, batch, seq, 2)``), but the attention layers index the rows as
        # ``(batch, seq, 2)``. Drop the axes the cross-attention path adds.
        data = self.cond
        while data.ndim > 3 and data.shape[0] == 1:
            data = data[0]
        if data.ndim == 2:
            data = data[None]
        return self._copy_with(repeat_to_batch_size(data, batch_size).to(device))


class ConditionHasAttentionBias(Condition):
    """A batch-wide flag telling the attention layers that a key bias is present."""

    def process_cond(self, batch_size, device, **kwargs):
        return self

    def can_concat(self, other):
        return True

    def concat(self, others):
        # ``cond`` is a plain bool once the per-prompt flags are folded together;
        # it is only a tensor while the individual conditioning rows are separate.
        def _truthy(value):
            if isinstance(value, torch.Tensor):
                return bool(value.any().item())
            return bool(value)

        return any(_truthy(condition.cond) for condition in [self, *others])


def stack_prompt_weight_metadata(key: str, values: list) -> torch.Tensor | list:
    """Combine per-prompt prompt-weight metadata into one sampler-friendly value.

    ``stack_conditioning`` runs before the sampler slices a conditioning row per
    image, so every value it produces must support ``value[batch_indices]`` and
    ``.shape``. Token-weight rows therefore stack into a single ``(batch, seq, 2)``
    tensor. The remaining keys are only consulted as booleans/strings by the
    attention layers, so they collapse to one representative value instead of
    growing a batch axis that nothing reads.
    """
    if any(value is None for value in values):
        return None

    if key == TOKEN_WEIGHTS:
        rows = [torch.as_tensor(value) for value in values]
        if any(row.shape != rows[0].shape for row in rows):
            # different prompts of the same batch may tokenize to different
            # lengths; keep them apart and let the sampler treat this as unstackable
            return None
        return torch.stack(rows)

    if key == HAS_ATTENTION_BIAS:
        return any(bool(torch.as_tensor(value).any().item()) for value in values)

    return values[0]


class ConditionConstant(Condition):
    def __init__(self, cond):
        self.cond = cond

    def process_cond(self, batch_size, device, **kwargs):
        return self._copy_with(self.cond)

    def can_concat(self, other):
        if self.cond != other.cond:
            return False
        return True

    def concat(self, others):
        return self.cond


def conditioning_shape(row):
    if not isinstance(row, dict):
        return row.shape

    # Prompt-weight bookkeeping is metadata, not conditioning data: it must not
    # change the grouping (and therefore the batching) of the conditioning rows.
    return tuple((key, value.shape) for key, value in row.items() if key not in PROMPT_WEIGHT_KEYS and hasattr(value, "shape"))


def compile_conditions(cond):
    if cond is None:
        return None
    if isinstance(cond, list):
        from modules.prompt_parser import stack_conditioning

        groups = {}
        for i, row in enumerate(cond):
            groups.setdefault(conditioning_shape(row), []).append(i)
        result = []
        for indices in groups.values():
            compiled = compile_conditions(stack_conditioning([cond[i] for i in indices]))[0]
            compiled["batch_indices"] = indices
            result.append(compiled)
        return result

    if isinstance(cond, torch.Tensor):
        result = dict(
            cross_attn=cond,
            model_conds=dict(c_crossattn=ConditionCrossAttn(cond)),
        )
        return [result]

    cross_attn = cond["crossattn"]
    model_conds = {"c_crossattn": ConditionCrossAttn(cross_attn)}
    result = dict(cross_attn=cross_attn, model_conds=model_conds)

    if "vector" in cond:
        pooled_output = cond["vector"]
        result["pooled_output"] = pooled_output
        model_conds["y"] = Condition(pooled_output)

    # Prompt weights are only ever attached by engines that understand them (Krea 2
    # and MOSS-Image), and they travel with the conditioning instead of being
    # global, so other architectures never see them.
    if TOKEN_WEIGHTS in cond:
        model_conds[TOKEN_WEIGHTS] = ConditionTokenWeights(cond[TOKEN_WEIGHTS])

    if HAS_ATTENTION_BIAS in cond:
        model_conds[HAS_ATTENTION_BIAS] = ConditionHasAttentionBias(cond[HAS_ATTENTION_BIAS])

    if PROMPT_WEIGHT_ENGINE in cond:
        model_conds[PROMPT_WEIGHT_ENGINE] = ConditionConstant(cond[PROMPT_WEIGHT_ENGINE])

    if "guidance" in cond:
        model_conds["guidance"] = Condition(cond["guidance"])

    return [result]


def compile_weighted_conditions(cond, weights):
    if isinstance(cond, list):
        from modules.prompt_parser import stack_conditioning

        groups = {}
        for image, composition in enumerate(weights):
            for term, (index, weight) in enumerate(composition):
                key = (term, conditioning_shape(cond[index]), weight)
                groups.setdefault(key, []).append((image, index))
        results = []
        for (_, _, weight), rows in groups.items():
            compiled = compile_conditions(stack_conditioning([cond[index] for _, index in rows]))[0]
            compiled.update(batch_indices=[image for image, _ in rows], strength=weight)
            results.append(compiled)
        return results
    transposed = list(map(list, zip(*weights)))
    results = []

    for cond_pre in transposed:
        current_indices = []
        current_weight = 0
        for i, w in cond_pre:
            current_indices.append(i)
            current_weight = w

        if hasattr(cond, "advanced_indexing"):
            feed = cond.advanced_indexing(current_indices)
        else:
            feed = cond[current_indices]

        h = compile_conditions(feed)
        h[0]["strength"] = current_weight
        results += h

    return results
