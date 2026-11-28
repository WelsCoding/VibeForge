# https://github.com/Comfy-Org/ComfyUI/blob/v0.42.0/comfy/text_encoders/moss_image.py
# Prompt weighting follows https://github.com/levzzz5154/ComfyUI-MOSS-PromptWeight

import codecs
import contextlib
import functools
import numbers

import torch

from backend.args import dynamic_args
from backend.text_processing import emphasis
from backend.text_processing.prompt_conditioning import (
    HAS_ATTENTION_BIAS,
    PROMPT_WEIGHT_ENGINE,
    TOKEN_WEIGHTS,
    build_token_weights,
    has_attention_bias,
    neutral_weights,
)
from backend.text_processing.prompt_weight import map_span_to_tokens, parse_prompt_weights

from ._comfy import EMBEDDINGS, INF, SDClipModel, SDTokenizer

#: Text token id of the ``<|image_pad|>`` placeholder in the Qwen3.5 tokenizer.
MOSS_IMAGE_PAD = 248056

#: Character placeholders are single characters, so spans do not move on unescaping.
_HOLE = "\x00"


def _byte_decoder() -> dict[str, int]:
    """GPT-2 byte-level BPE alphabet, rebuilt because transformers 5 dropped it."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    decoder = {chr(byte): byte for byte in printable}
    decoder.update({chr(256 + index): byte for index, byte in enumerate(value for value in range(256) if value not in printable)})
    return decoder


BYTE_DECODER = _byte_decoder()


def _common_prefix(left: list[int], right: list[int]) -> int:
    length = 0
    while length < min(len(left), len(right)) and left[length] == right[length]:
        length += 1
    return length


class Qwen359BEngine:
    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder, layer="last", layer_idx=None, special_tokens={"pad": 248044}, layer_norm_hidden_state=False, enable_attention_masks=True, return_attention_masks=True)
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_start_token=False, has_end_token=False, pad_to_max_length=False, max_length=INF, min_length=1, pad_token=248044)

        self.llama_template = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"

        self.vision_block = "<|vision_start|><|image_pad|><|vision_end|>"

    @property
    def emphasis(self) -> "emphasis.Emphasis":
        return emphasis.EmphasisNone()

    def tokenize(self, texts: str | list[str]) -> EMBEDDINGS | list[EMBEDDINGS]:
        if isinstance(texts, str):
            return self.tokenizer.tokenizer(self.llama_template.format(parse_prompt_weights(texts)[0]))["input_ids"]
        else:
            return [self.tokenizer.tokenizer(self.llama_template.format(parse_prompt_weights(text)[0]))["input_ids"] for text in texts]

    def __call__(self, texts: list[str], images: list[torch.Tensor] = [], apply_prompt_weights: bool = True) -> list[torch.Tensor] | dict[str, list[torch.Tensor]]:
        if any(emphasis.uses_emphasis(text) for text in texts):
            dynamic_args.last_extra_generation_params["Emphasis"] = "None"

        images = images or []
        parsed = []
        for line in texts:
            parsed.append(parse_prompt_weights(line) if apply_prompt_weights else (line, []))

        weighted = apply_prompt_weights and any(weight != 1.0 for _, terms in parsed for _, _, weight in terms)

        zs: list[torch.Tensor] = []
        rows: list[torch.Tensor] = []
        cache: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {}

        for clean_text, terms in parsed:
            clean_text = clean_text.strip() or " "
            if clean_text not in cache:
                cache[clean_text] = self._encode(clean_text, images, terms if weighted else None)

            cond, weights = cache[clean_text]
            zs.extend(cond)
            rows.append(weights if weights is not None else neutral_weights(cond.shape[1]))

        if not weighted:
            return zs

        return {
            "crossattn": zs,
            TOKEN_WEIGHTS: rows,
            HAS_ATTENTION_BIAS: [torch.tensor([has_attention_bias(row)], dtype=torch.bool) for row in rows],
            PROMPT_WEIGHT_ENGINE: ["moss"] * len(rows),
        }

    # region Encoding

    def _encode(self, text: str, images: list[torch.Tensor], terms: list | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        chunk = self._tokenize_with_weights(text, images)

        weights = None
        if terms:
            weights = self._token_weights(text, chunk, terms)

        if weights is None:
            return self.text_encoder.encode_token_weights(chunk)[0], None

        with self._weighted_encoder(weights):
            cond = self.text_encoder.encode_token_weights(chunk)[0]

        return cond, weights

    def _token_weights(self, text: str, chunk, terms: list) -> torch.Tensor | None:
        """Map the weighted character spans of ``text`` onto conditioning rows."""
        sequence_length = len(chunk[0])
        token_ids = [int(item[0]) if isinstance(item[0], numbers.Integral) else -1 for item in chunk[0]]

        offsets, (start, end) = self._token_offsets(token_ids)
        if end <= start:
            return None

        rows: list[dict[int, float]] = []
        for phrase_start, phrase_end, weight in terms:
            positions = map_span_to_tokens(offsets, token_ids, (phrase_start, phrase_end), (start, end))
            if not positions:
                continue
            rows.append({position: weight for position in positions})

        if not rows:
            return None

        # ``encode_token_weights`` drops the template tokens before ``start``.
        shifted = [{position - start: weight for position, weight in row.items()} for row in rows]
        weights = build_token_weights(shifted, sequence_length - start, engine="moss")
        if (weights[:, 0] == 1.0).all() and (weights[:, 1] == 0.0).all():
            return None
        return weights

    def _token_offsets(self, token_ids: list[int]) -> tuple[list, tuple[int, int]]:
        """Return prompt-local character ranges for every token of ``token_ids``."""
        empty_ids = self._tokenize_ids(self.llama_template.format(""))
        start = _common_prefix(token_ids, empty_ids)
        end = max(start, len(token_ids) - _common_prefix(token_ids[::-1], empty_ids[::-1]))

        offsets: list[tuple[int, int] | None] = [None] * len(token_ids)
        if end <= start:
            return offsets, (start, end)

        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        prompt = ""
        for index, token in enumerate(self._token_strings(token_ids[start:end])):
            low = len(prompt)
            prompt += decoder.decode(bytes(BYTE_DECODER.get(char, 0) for char in token))
            offsets[start + index] = (low, max(len(prompt), low + 1))

        return offsets, (start, end)

    # region Encoder weighting

    @contextlib.contextmanager
    def _weighted_encoder(self, weights: torch.Tensor):
        """Bias the phrase tokens inside the causal Qwen3.5 text encoder.

        The encoder is causal, so without this the words *after* a weighted phrase
        would still carry the unweighted concept on at full strength. Full
        attention layers get the logit bias and the value scaling. ``GatedDeltaNet``
        layers have no softmax, so the bias is put on the logit of ``beta`` (how
        strongly a token is written into the recurrent state), and the causal
        convolution input is scaled down for muted phrases.
        """
        saved = []

        bias = weights[:, 1]
        value_scale = weights[:, 0]
        write_bias = bias + value_scale.clamp(min=0.0).log()
        conv_scale = write_bias.exp().clamp(max=1.0)

        for module in self.text_encoder.transformer.modules():
            kind = type(module).__name__

            if kind == "GatedAttention":
                saved.append(self._patch(module, "forward", _biased_attention, bias))
                if not torch.allclose(value_scale, torch.ones_like(value_scale)):
                    saved.append(self._patch(module.v_proj, "forward", _scaled_output, value_scale))
            elif kind == "GatedDeltaNet":
                saved.append(self._patch(module.in_proj_b, "forward", _shifted_output, write_bias))
                saved.append(self._patch(module.in_proj_qkv, "forward", _scaled_output, conv_scale))

        try:
            yield
        finally:
            for module, original in reversed(saved):
                module.forward = original

    @staticmethod
    def _patch(module, name: str, wrapper, table: torch.Tensor):
        original = getattr(module, name)
        setattr(module, name, functools.partial(wrapper, original, table))
        return module, original

    # endregion

    # region Tokenizer helpers

    def _token_strings(self, token_ids: list[int]) -> list[str]:
        tokenizer = self.tokenizer.tokenizer
        if hasattr(tokenizer, "convert_ids_to_tokens"):
            return tokenizer.convert_ids_to_tokens(token_ids)

        return [tokenizer.convert_ids_to_tokens([token_id])[0] for token_id in token_ids]

    def _tokenize_ids(self, text: str) -> list[int]:
        token_ids = self.tokenizer.tokenizer(text)["input_ids"]
        if torch.is_tensor(token_ids):
            token_ids = token_ids.tolist()
        if token_ids and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
        return [int(token_id) for token_id in token_ids]

    def _tokenize_with_weights(self, text: str, images: list[torch.Tensor]):
        if len(images) > 0:
            refs = "".join(f"Picture {index + 1}: {self.vision_block}" for index in range(len(images)))
            llama_text = self.llama_template.format(refs + text)
        else:
            llama_text = self.llama_template.format(text)

        tokens = self.tokenizer.tokenize_with_weights(llama_text, disable_weights=True)

        embed_count = 0
        for row in tokens:
            for index in range(len(row)):
                if isinstance(row[index][0], (int, float)) and row[index][0] == MOSS_IMAGE_PAD:
                    if len(images) > embed_count:
                        row[index] = ({"type": "image", "data": images[embed_count], "original_type": "image"},) + row[index][1:]
                        embed_count += 1

        return tokens

    # endregion


# region Wrappers used by the encoder patching


def _biased_attention(original, table: torch.Tensor, *args, **kwargs):
    attention_mask = kwargs.get("attention_mask")
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask + table.to(attention_mask)
    return original(*args, **kwargs)


def _row_table(output: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Broadcast a per-token table onto a ``(batch, sequence, features)`` output."""
    return table.to(output).reshape(1, -1, 1)


def _scaled_output(original, table: torch.Tensor, *args, **kwargs):
    output = original(*args, **kwargs)
    return output * _row_table(output, table)


def _shifted_output(original, table: torch.Tensor, *args, **kwargs):
    output = original(*args, **kwargs)
    return output + _row_table(output, table)


# endregion
