"""Shared ``(phrase:weight)`` parsing for the native prompt-weight engines.

Krea 2 and MOSS-Image run their diffusion models on top of LLM text encoders
(`Qwen3-VL` and `Qwen3.5`) whose prompts cannot be weighted through
Automatic1111's emphasis implementation: the tokenizer strips the markup and the
weights would otherwise end up as literal text. Instead, the markup is parsed
here, removed from the text, and the affected token positions are reported back
so that the attention layers can bias (or mute) them.

The syntax follows ComfyUI: the weight is the number after the *last* colon of a
group, so a group may contain colons and nested groups, e.g.
``({"caption":"hakurei reimu"}:2)``. Groups without a numeric weight are kept as
literal text, e.g. ``girl (touhou)``. Parentheses whose text itself ends in
``:number)`` can be escaped as ``\\(12:30\\)``.
"""

import re
import unicodedata

#: Matches a plain decimal number, optionally negative (e.g. ``1``, ``0.5``, ``-2``).
WEIGHT_PATTERN = re.compile(r"-?\d*\.?\d+")

#: Matches a single weight group, kept for callers that need a quick check.
WEIGHT_GROUP_PATTERN = re.compile(r"\(([^():]*):\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*\)")

_ESCAPED_OPEN = "\x01"
_ESCAPED_CLOSE = "\x02"


def normalize_text(text: str) -> str:
    """Normalize like the tokenizer does, so character spans stay aligned."""
    return unicodedata.normalize("NFC", text)


def escape_parentheses(text: str) -> str:
    """Replace escaped parentheses with one-character placeholders."""
    return text.replace("\\(", _ESCAPED_OPEN).replace("\\)", _ESCAPED_CLOSE)


def unescape_parentheses(text: str) -> str:
    return text.replace(_ESCAPED_OPEN, "(").replace(_ESCAPED_CLOSE, ")")


def split_groups(text: str) -> list[str]:
    """Split into top-level text chunks and balanced ``(...)`` groups.

    Unmatched parentheses stay plain text, e.g. ``smile :)``.
    """
    out: list[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(text):
        if char == "(":
            if depth == 0:
                out.append(text[start:index])
                start = index
            depth += 1
        elif char == ")" and depth:
            depth -= 1
            if depth == 0:
                out.append(text[start : index + 1])
                start = index + 1

    if depth:
        # Unbalanced: keep the dangling "(" literal and re-parse the remainder.
        return out + ["("] + split_groups(text[start + 1 :])

    return out + [text[start:]]


def _strip_weights(text: str, terms: list, base: int = 0) -> str:
    """Remove weight markup and record the character spans of weighted phrases.

    ``terms`` is filled with ``(start, end, weight)`` tuples whose offsets refer
    to the stripped text. Nested groups are appended after their parent, so they
    override it when spans are applied in order.
    """
    out = ""
    for chunk in split_groups(text):
        if len(chunk) < 2 or chunk[0] != "(" or chunk[-1] != ")":
            out += chunk
            continue

        phrase, _, weight = chunk[1:-1].rpartition(":")
        if not phrase.strip() or WEIGHT_PATTERN.fullmatch(weight.strip()) is None:
            # Not a weighted group: keep the parentheses and recurse inside.
            out += "(" + _strip_weights(chunk[1:-1], terms, base + len(out) + 1) + ")"
            continue

        index = len(terms)
        terms.append(None)  # placeholder, so nested groups are ordered after this one
        offset = base + len(out)
        phrase = _strip_weights(phrase, terms, offset)
        terms[index] = (
            offset + len(phrase) - len(phrase.lstrip()),
            offset + len(phrase.rstrip()),
            float(weight),
        )
        out += phrase

    return out


def parse_prompt_weights(text: str) -> tuple[str, list[tuple[int, int, float]]]:
    """Return the prompt without weight markup, plus the weighted character spans."""
    terms: list[tuple[int, int, float]] = []
    stripped = unescape_parentheses(_strip_weights(escape_parentheses(normalize_text(text)), terms))
    return stripped, terms


def phrase_spans(text: str) -> tuple[str, list[tuple[str, float]]]:
    """Return the stripped prompt and its weighted phrases as strings."""
    stripped, terms = parse_prompt_weights(text)
    return stripped, [(stripped[start:end], weight) for start, end, weight in terms]


def has_weight_markup(text: str) -> bool:
    """Whether the prompt contains at least one group with a weight other than 1.0."""
    return any(weight != 1.0 for _, _, weight in parse_prompt_weights(text)[1])


def map_span_to_tokens(offsets: list[tuple[int, int] | None], tokens: list[int], span: tuple[int, int], valid: tuple[int, int]) -> list[int]:
    """Return the token indices covered by a character span.

    ``offsets`` holds prompt-local ``(char_start, char_end)`` for every token of
    ``tokens`` (``None`` for tokens that do not belong to the prompt, such as the
    chat-template prefix or image placeholders). ``valid`` restricts the search
    to a token index range. A token counts as covered when its character range
    overlaps the phrase, so BPE merges at a phrase boundary are included.
    """
    start, end = valid
    found: list[int] = []
    for index in range(start, min(end, len(offsets))):
        token_span = offsets[index]
        if token_span is None:
            continue
        if token_span[0] < span[1] and token_span[1] > span[0]:
            found.append(index)
    return found
