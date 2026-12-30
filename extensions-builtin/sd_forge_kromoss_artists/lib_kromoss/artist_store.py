"""Local Kromoss artist-table loading, ``@artist`` parsing and MOSS prefix injection.

Adapted from ``lodestones/kromoss-artist-embeddings``'s standalone ComfyUI node.
Unlike textual inversion, these files contain an ``[N, 4096]`` table in Qwen3.5's
hidden space. They are never registered with, or dispatched through, Forge's
textual-inversion loader.

One artist occupies ``T_i >= 1`` consecutive rows (``[N, 4096]`` with
``N == sum(T_i)``). The optional ``token_counts`` LUT in the vocabulary JSON
(or embedded ``vocab_json``) supplies ``T_i``; when it is absent every artist
owns exactly one row, which keeps the original single-token format working.

Based on: https://huggingface.co/lodestones/kromoss-artist-embeddings
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import math
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable

import torch
from safetensors import safe_open

from backend.text_processing.prompt_conditioning import (
    HAS_ATTENTION_BIAS,
    PROMPT_WEIGHT_ENGINE,
    TOKEN_WEIGHTS,
    bias_for,
    has_attention_bias,
    neutral_weights,
)

logger = logging.getLogger("kromoss_artists")

MOSS_TEXT_DIM = 4096
DEFAULT_REF_TOKENS = 64
AUTO_VOCAB = "Auto (embedded / matching JSON)"

_OUTER_WEIGHT_RE = re.compile(r"^\(\s*(.+?)\s*:\s*([0-9]*\.?[0-9]+)\s*\)$")
_TRAILING_WEIGHT_RE = re.compile(r"^(.+?)\s*:\s*([0-9]*\.?[0-9]+)$")


@dataclass(frozen=True)
class ParsedArtist:
    raw: str
    name: str
    index: int
    weight: float
    offset: int = -1
    num_tokens: int = 1


@dataclass
class VocabIndex:
    path: str
    artists: list[str]
    counts: dict[str, int]
    sha256: str
    by_name: dict[str, int]
    by_alt: dict[str, int]
    ranked: list[tuple[str, int, str]]
    # Per-artist prefix token counts, their starting row in the table, and the
    # table row count they require (sum of token_counts).
    token_counts: list[int] = field(default_factory=list)
    offsets: list[int] = field(default_factory=list)
    total_tokens: int = 0

    def artist_rows(self, index: int) -> tuple[int, int]:
        """Return ``(offset, num_tokens)`` for an artist, tolerating a bare index."""
        num_tokens = int(self.token_counts[index]) if index < len(self.token_counts) else 1
        offset = int(self.offsets[index]) if index < len(self.offsets) else int(index)
        return offset, max(1, num_tokens)


def get_embedding_dirs() -> list[Path]:
    """Return Forge's configured embeddings directory, plus its singular alias.

    ``--embeddings-dir`` defaults to ``models/embeddings``. Some documentation
    calls it ``models/embedding``; an existing directory with that name is also
    searched without changing Forge's textual-inversion configuration.
    """
    from modules import shared
    from modules.paths_internal import models_path

    directories = [Path(shared.cmd_opts.embeddings_dir)]
    singular = Path(models_path) / "embedding"
    if singular not in directories and singular.is_dir():
        directories.append(singular)
    return directories


def _directories(directories: Iterable[str | os.PathLike] | None = None) -> tuple[Path, ...]:
    source = get_embedding_dirs() if directories is None else directories
    result = []
    for directory in source:
        path = Path(directory).expanduser().absolute()
        if path not in result:
            result.append(path)
    return tuple(result)


def _safe_resolve(filename: str, suffix: str, directories: Iterable[str | os.PathLike] | None = None) -> Path | None:
    """Resolve a dropdown value inside an embeddings root, never an arbitrary path."""
    if not filename or filename == AUTO_VOCAB:
        return None
    relative = Path(str(filename).strip())
    if relative.is_absolute() or ".." in relative.parts or relative.suffix.lower() != suffix:
        return None

    for root in _directories(directories):
        try:
            resolved_root = root.resolve(strict=True)
        except OSError:
            continue
        candidate = (resolved_root / relative).resolve()
        if not candidate.is_relative_to(resolved_root) or not candidate.is_file():
            continue
        if candidate.suffix.lower() == suffix:
            return candidate
    return None


def resolve_embedding_path(filename: str, directories: Iterable[str | os.PathLike] | None = None) -> Path | None:
    return _safe_resolve(filename, ".safetensors", directories)


def resolve_vocab_path(filename: str, directories: Iterable[str | os.PathLike] | None = None) -> Path | None:
    return _safe_resolve(filename, ".json", directories)


def _relative_files(suffix: str, directories: Iterable[str | os.PathLike] | None = None) -> list[tuple[str, Path]]:
    found: dict[str, Path] = {}
    for root in _directories(directories):
        if not root.is_dir():
            continue
        try:
            resolved_root = root.resolve(strict=True)
        except OSError:
            continue
        for path in resolved_root.rglob(f"*{suffix}"):
            try:
                if not path.is_file() or not path.resolve().is_relative_to(resolved_root):
                    continue
                relative = path.relative_to(resolved_root).as_posix()
            except OSError:
                continue
            found.setdefault(relative, path)
    # Keep top-level downloads ahead of benchmark files in subdirectories.
    return sorted(found.items(), key=lambda item: ("/" in item[0], item[0].lower()))


def artist_table_shape(path: Path) -> tuple[int, int] | None:
    """Read only a safetensors header; return a valid MOSS artist-table shape."""
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            if "weight" not in handle.keys():
                return None
            weight_slice = handle.get_slice("weight")
            if weight_slice.get_dtype() not in {"F64", "F32", "F16", "BF16"}:
                return None
            shape = tuple(weight_slice.get_shape())
    except Exception:
        return None
    if len(shape) != 2 or shape[0] < 1 or shape[1] != MOSS_TEXT_DIM:
        return None
    return int(shape[0]), int(shape[1])


def list_embedding_files(directories: Iterable[str | os.PathLike] | None = None) -> list[str]:
    """List compatible local artist tables; ordinary TI files are deliberately excluded."""
    return [name for name, path in _relative_files(".safetensors", directories) if artist_table_shape(path) is not None]


def list_vocab_files(directories: Iterable[str | os.PathLike] | None = None) -> list[str]:
    return [name for name, _ in _relative_files(".json", directories)]


class _Cache:
    def __init__(self, max_tables: int = 4):
        self._lock = threading.RLock()
        self._vocabs: OrderedDict[tuple[str, int, int], VocabIndex] = OrderedDict()
        self._embedded_vocabs: OrderedDict[tuple[str, int, int], VocabIndex | None] = OrderedDict()
        self._tables: OrderedDict[tuple[str, int, int], tuple[torch.Tensor, dict[str, str]]] = OrderedDict()
        self.max_tables = max_tables

    @staticmethod
    def _key(path: Path) -> tuple[str, int, int]:
        real = os.path.realpath(str(path))
        stat = os.stat(real)
        return real, stat.st_mtime_ns, stat.st_size

    @staticmethod
    def _drop_stale(cache: OrderedDict, real: str) -> None:
        for key in [key for key in cache if key[0] == real]:
            del cache[key]

    @staticmethod
    def _trim(cache: OrderedDict, limit: int) -> None:
        while len(cache) > limit:
            cache.popitem(last=False)

    def get_vocab(self, path: Path) -> VocabIndex:
        key = self._key(path)
        with self._lock:
            cached = self._vocabs.get(key)
            if cached is not None:
                self._vocabs.move_to_end(key)
                return cached
        vocab = _parse_vocab(json.loads(Path(key[0]).read_text(encoding="utf-8")), source_path=key[0])
        with self._lock:
            self._drop_stale(self._vocabs, key[0])
            self._vocabs[key] = vocab
            self._trim(self._vocabs, 16)
        return vocab

    def get_embedded_vocab(self, path: Path) -> VocabIndex | None:
        key = self._key(path)
        with self._lock:
            if key in self._embedded_vocabs:
                self._embedded_vocabs.move_to_end(key)
                return self._embedded_vocabs[key]
        metadata = read_safetensors_meta(Path(key[0]))
        raw_json = metadata.get("vocab_json", "")
        vocab = _parse_vocab(json.loads(raw_json), source_path=f"{key[0]}#vocab_json") if raw_json else None
        with self._lock:
            self._drop_stale(self._embedded_vocabs, key[0])
            self._embedded_vocabs[key] = vocab
            self._trim(self._embedded_vocabs, 16)
        return vocab

    def get_table(self, path: Path) -> tuple[torch.Tensor, dict[str, str]]:
        key = self._key(path)
        with self._lock:
            cached = self._tables.get(key)
            if cached is not None:
                self._tables.move_to_end(key)
                return cached
        with safe_open(key[0], framework="pt", device="cpu") as handle:
            metadata = dict(handle.metadata() or {})
            if "weight" not in handle.keys():
                raise ValueError(f"Kromoss artist table {path.name!r} has no 'weight' tensor")
            table = handle.get_tensor("weight")
        if table.ndim != 2 or table.shape[1] != MOSS_TEXT_DIM or table.shape[0] < 1:
            raise ValueError(
                f"{path.name!r} is not a Kromoss MOSS artist table: expected [N, {MOSS_TEXT_DIM}], "
                f"got {tuple(table.shape)}"
            )
        if not table.is_floating_point():
            raise ValueError(f"Kromoss artist table {path.name!r} must contain floating-point vectors")
        with self._lock:
            self._drop_stale(self._tables, key[0])
            self._tables[key] = (table, metadata)
            self._trim(self._tables, self.max_tables)
        return table, metadata


CACHE = _Cache()


def compute_vocab_sha256(artists: list[str], version: int = 1) -> str:
    payload = json.dumps(
        {"version": int(version), "artists": artists},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _resolve_token_counts(raw_token_counts: Any, artists: list[str], source_path: str) -> list[int]:
    """Normalize the optional per-artist ``token_counts`` LUT.

    Absent means one row per artist, exactly like the original single-token
    format. A list must match the artists one-to-one; a dict is keyed by artist
    name and defaults missing entries to a single token.
    """
    if raw_token_counts is None:
        return [1] * len(artists)
    if isinstance(raw_token_counts, dict):
        token_counts = [int(raw_token_counts.get(artist, 1)) for artist in artists]
    elif isinstance(raw_token_counts, list):
        if len(raw_token_counts) != len(artists):
            raise ValueError(
                f"token_counts length ({len(raw_token_counts)}) does not match the "
                f"{len(artists)} artists in {Path(source_path).name}"
            )
        token_counts = [int(count) for count in raw_token_counts]
    else:
        raise ValueError(f"Unsupported token_counts format in {Path(source_path).name}")
    if any(count < 1 for count in token_counts):
        raise ValueError(f"Artist token_counts entries must be >= 1 in {Path(source_path).name}")
    return token_counts


def token_offsets(token_counts: list[int]) -> tuple[list[int], int]:
    """Return the first table row of each artist plus the total row count."""
    offsets: list[int] = []
    total = 0
    for count in token_counts:
        offsets.append(total)
        total += int(count)
    return offsets, total


def _parse_vocab(raw: Any, source_path: str) -> VocabIndex:
    version = 1
    raw_token_counts: Any = None
    if isinstance(raw, list):
        artists = [str(artist) for artist in raw]
        counts: dict[str, int] = {}
        expected_sha = ""
    elif isinstance(raw, dict) and isinstance(raw.get("artists"), list):
        version = int(raw.get("version", 1))
        artists = [str(artist) for artist in raw["artists"]]
        raw_counts = raw.get("counts") or {}
        if isinstance(raw_counts, dict):
            counts = {str(name): int(count) for name, count in raw_counts.items()}
        elif isinstance(raw_counts, list) and len(raw_counts) == len(artists):
            counts = {artist: int(count) for artist, count in zip(artists, raw_counts)}
        else:
            counts = {}
        raw_token_counts = raw.get("token_counts")
        expected_sha = str(raw.get("sha256") or "")
    else:
        raise ValueError(f"Unsupported artist vocabulary JSON format in {Path(source_path).name}")

    if not artists or any(not artist.strip() for artist in artists):
        raise ValueError(f"Artist vocabulary in {Path(source_path).name} is empty or contains an empty name")

    sha = compute_vocab_sha256(artists, version=version)
    if expected_sha and expected_sha != sha:
        raise ValueError(f"Artist vocabulary sha256 mismatch in {Path(source_path).name}")

    token_counts = _resolve_token_counts(raw_token_counts, artists, source_path)
    offsets, total_tokens = token_offsets(token_counts)

    by_name: dict[str, int] = {}
    by_alt: dict[str, int] = {}
    for index, name in enumerate(artists):
        low = name.lower()
        by_name.setdefault(low, index)
        by_alt.setdefault(low.replace("_", " "), index)
        by_alt.setdefault(low.replace(" ", "_"), index)

    ranked = sorted(
        [(name, counts.get(name, 0), name.lower().replace("_", " ")) for name in artists],
        key=lambda item: (-item[1], item[0]),
    )
    return VocabIndex(
        source_path,
        artists,
        counts,
        sha,
        by_name,
        by_alt,
        ranked,
        token_counts,
        offsets,
        total_tokens,
    )


def read_safetensors_meta(path: Path) -> dict[str, str]:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return dict(handle.metadata() or {})


def _sidecar_candidates(emb_path: Path) -> tuple[Path, ...]:
    return (
        emb_path.with_suffix(".json"),
        emb_path.parent / f"{emb_path.stem}_artists.json",
        emb_path.parent / "artists.json",
    )


def find_vocab_for_embeddings(emb_path: Path, extra_dirs: Iterable[str | os.PathLike] | None = None) -> Path | None:
    for candidate in _sidecar_candidates(emb_path):
        if candidate.is_file():
            return candidate

    try:
        want_sha = read_safetensors_meta(emb_path).get("vocab_sha256", "")
    except Exception:
        want_sha = ""

    search_dirs = [emb_path.parent]
    for directory in _directories(extra_dirs):
        if directory not in search_dirs:
            search_dirs.append(directory)
    fallback_artists_json = None
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        artists_json = directory / "artists.json"
        if artists_json.is_file() and fallback_artists_json is None:
            fallback_artists_json = artists_json
        if want_sha:
            for path in sorted(directory.glob("*.json")):
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict) and raw.get("sha256") == want_sha:
                        return path
                except Exception:
                    continue
    return fallback_artists_json


def load_vocab_for_embeddings(
    emb_path: Path,
    vocab_path: Path | None = None,
    extra_dirs: Iterable[str | os.PathLike] | None = None,
) -> VocabIndex | None:
    if vocab_path is not None:
        return CACHE.get_vocab(vocab_path) if vocab_path.is_file() else None
    for candidate in _sidecar_candidates(emb_path)[:2]:
        if candidate.is_file():
            return CACHE.get_vocab(candidate)
    embedded = CACHE.get_embedded_vocab(emb_path)
    if embedded is not None:
        return embedded
    fallback = find_vocab_for_embeddings(emb_path, extra_dirs)
    return CACHE.get_vocab(fallback) if fallback is not None else None


def _fit_single_artist_rows(vocab: VocabIndex, rows: int) -> VocabIndex:
    """A ``[T, 4096]`` table for one artist with no ``token_counts`` is ``T`` tokens.

    This matches upstream and keeps pre-``token_counts`` single-artist tables
    loadable, while ordinary one-token tables (``T == 1``) stay untouched.
    """
    if len(vocab.artists) != 1 or vocab.total_tokens != 1 or rows <= 1:
        return vocab
    return replace(vocab, token_counts=[int(rows)], offsets=[0], total_tokens=int(rows))


def load_table_and_vocab(
    emb_path: Path,
    vocab_path: Path | None = None,
    extra_dirs: Iterable[str | os.PathLike] | None = None,
) -> tuple[torch.Tensor, VocabIndex]:
    if not emb_path.is_file():
        raise FileNotFoundError(f"Kromoss artist embedding table not found: {emb_path.name}")
    vocab = load_vocab_for_embeddings(emb_path, vocab_path=vocab_path, extra_dirs=extra_dirs)
    if vocab is None:
        raise FileNotFoundError(
            f"No artist vocabulary found for {emb_path.name}. Select its JSON file, place "
            f"{emb_path.stem}.json beside it, or use a table with embedded vocab_json metadata."
        )
    table, metadata = CACHE.get_table(emb_path)
    rows = int(table.shape[0])
    vocab = _fit_single_artist_rows(vocab, rows)
    if vocab.total_tokens != rows and vocab_path is None:
        # A stale/moved sidecar without token_counts would shadow a correct
        # embedded vocab_json and report a bogus row count. Prefer the embedded
        # vocabulary when only it describes this table.
        embedded = CACHE.get_embedded_vocab(emb_path)
        if embedded is not None and embedded.path != vocab.path:
            fitted = _fit_single_artist_rows(embedded, rows)
            if fitted.total_tokens == rows:
                logger.warning(
                    "[Kromoss Artists] %s expects %d tokens but the table has %d rows; "
                    "using the embedded vocab_json (check the %s sidecar for a missing token_counts).",
                    Path(vocab.path).name,
                    vocab.total_tokens,
                    rows,
                    emb_path.stem,
                )
                vocab = fitted
    if vocab.total_tokens != rows:
        raise ValueError(
            f"Kromoss table/vocabulary row mismatch: {emb_path.name} has {rows} rows, "
            f"but the vocabulary describes {len(vocab.artists)} artists / "
            f"{vocab.total_tokens} prefix tokens. For multi-token tables the JSON needs "
            f"token_counts ({rows // max(1, len(vocab.artists))} rows per artist here, "
            f"summing to {rows}); single-token tables need exactly {len(vocab.artists)} rows."
        )
    expected_sha = metadata.get("vocab_sha256", "")
    if expected_sha and expected_sha != vocab.sha256:
        raise ValueError(f"vocab_sha256 mismatch between {emb_path.name} and the selected vocabulary JSON")
    return table, vocab


def lookup_artist(vocab: VocabIndex, name: str) -> int | None:
    normalized = " ".join(name.strip().split())
    if not normalized:
        return None
    low = normalized.lower()
    if low in vocab.by_name:
        return vocab.by_name[low]
    if low.startswith("@"):
        stripped = low[1:].strip()
        if stripped in vocab.by_name:
            return vocab.by_name[stripped]
        if stripped in vocab.by_alt:
            return vocab.by_alt[stripped]
        alternate = stripped.replace("_", " ")
        if alternate in vocab.by_alt:
            return vocab.by_alt[alternate]
    return vocab.by_alt.get(low)


def _parse_segment(segment: str, vocab: VocabIndex) -> tuple[str, int | None, float]:
    raw = segment.strip()
    if not raw:
        return "", None, 1.0

    # Exact lookup comes first so legitimate names containing ':' keep working.
    index = lookup_artist(vocab, raw)
    if index is not None:
        return vocab.artists[index], index, 1.0

    for pattern in (_OUTER_WEIGHT_RE, _TRAILING_WEIGHT_RE):
        match = pattern.match(raw)
        if match:
            inner, weight_text = match.group(1).strip(), match.group(2)
            weight = float(weight_text)
            index = lookup_artist(vocab, inner)
            if index is not None:
                return vocab.artists[index], index, weight
            return inner.lstrip("@").strip(), None, weight

    return raw.lstrip("@").strip(), None, 1.0


def parse_artists(text: str, vocab: VocabIndex, *, unknown_mode: str = "warn_and_skip") -> tuple[list[ParsedArtist], list[str]]:
    if unknown_mode not in ("warn_and_skip", "error"):
        raise ValueError(f"Unsupported unknown_artist mode {unknown_mode!r}")
    if not text or not text.strip():
        return [], []

    resolved: list[ParsedArtist] = []
    unknown: list[str] = []
    for part in [part.strip() for part in re.split(r"[,\n]+", text) if part.strip()]:
        name, index, weight = _parse_segment(part, vocab)
        if index is None:
            unknown.append(name or part)
            suggestions = [item["name"] for item in search_artists(vocab, name or part, limit=5)]
            if not suggestions:
                suggestions = difflib.get_close_matches((name or part).lower(), vocab.artists, n=5, cutoff=0.5)
            hint = f" Did you mean: {', '.join('@' + item for item in suggestions)}?" if suggestions else ""
            message = f"[Kromoss Artists] Unknown artist {part!r}.{hint}"
            if unknown_mode == "error":
                raise ValueError(message)
            logger.warning(message)
            continue
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"Invalid weight for artist {part!r}")
        if weight == 0.0:
            continue
        offset, num_tokens = vocab.artist_rows(index)
        resolved.append(ParsedArtist(part, name, index, weight, offset, num_tokens))
    return resolved, unknown


def search_artists(vocab: VocabIndex, query: str, limit: int = 25) -> list[dict[str, Any]]:
    limit = max(1, min(int(limit), 100))
    normalized = " ".join((query or "")[:256].strip().split()).lower()
    if normalized.startswith("@"):
        normalized = normalized[1:].strip()
    if not normalized:
        return [{"name": name, "count": count} for name, count, _ in vocab.ranked[:limit]]

    alternate_query = normalized.replace("_", " ")
    exact: list[tuple[str, int]] = []
    prefix: list[tuple[str, int]] = []
    substring: list[tuple[str, int]] = []
    for name, count, alternate in vocab.ranked:
        low = name.lower()
        if low == normalized or alternate == alternate_query:
            exact.append((name, count))
        elif low.startswith(normalized) or alternate.startswith(alternate_query):
            prefix.append((name, count))
        elif normalized in low or alternate_query in alternate:
            substring.append((name, count))
    return [{"name": name, "count": count} for name, count in (exact + prefix + substring)[:limit]]


def prompt_length_bias(sequence_length: int, *, ref_tokens: int = 0, length_comp: float = 0.0) -> float:
    reference = DEFAULT_REF_TOKENS if ref_tokens <= 0 else int(ref_tokens)
    if length_comp <= 0.0 or sequence_length <= reference:
        return 0.0
    return float(length_comp) * math.log(float(sequence_length) / float(reference))


def _artist_token_slice(table: torch.Tensor, artist: ParsedArtist) -> torch.Tensor:
    """Return one artist's ``[T_i, D]`` float32 token rows."""
    start = artist.offset if artist.offset >= 0 else artist.index
    num_tokens = max(1, int(artist.num_tokens))
    if start < 0 or start + num_tokens > table.shape[0]:
        raise ValueError(
            f"Kromoss artist {artist.name!r} needs table rows {start}..{start + num_tokens - 1}, "
            f"but the table only has {table.shape[0]} rows"
        )
    return table[start : start + num_tokens].float()


def _norm_preserving_mix(vectors: torch.Tensor, weights: list[float]) -> torch.Tensor:
    """Weighted average of ``[M, D]`` or ``[M, T, D]`` vectors with the mean norm restored."""
    weight_tensor = torch.tensor(weights, dtype=torch.float32)
    while weight_tensor.ndim < vectors.ndim:
        weight_tensor = weight_tensor.unsqueeze(-1)
    weight_sum = weight_tensor.sum().clamp_min(1e-8)
    mixed = (vectors * weight_tensor).sum(dim=0, keepdim=True) / weight_sum
    norms = vectors.norm(dim=-1, keepdim=True)
    target_norm = (norms * weight_tensor).sum(dim=0, keepdim=True) / weight_sum
    mixed = mixed * (target_norm / mixed.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    # [1, T, D] -> [T, D] for the per-slot blend; the pooled blend stays [1, D].
    return mixed.squeeze(0) if mixed.ndim == 3 else mixed


def build_artist_prefix(
    table: torch.Tensor,
    parsed: list[ParsedArtist],
    *,
    mode: str = "concat",
    strength: float = 1.0,
    bias_mapping: str = "linear",
    extra_bias: float = 0.0,
) -> tuple[torch.Tensor | None, list[float]]:
    """Build ``(prefix [K, D], per-row attention bias [K])`` for the parsed artists.

    Multi-token artist tables (``T_i > 1`` rows per artist, heterogenous counts
    allowed) match the upstream ``kromoss-artist-embeddings`` prototype:

    * ``concat`` keeps every artist's ``[T_i, D]`` slice in order, so ``K`` is
      ``sum(T_i)``; each artist's bias applies to all of its own rows.
    * ``blend`` with one artist returns its exact ``[T_0, D]`` rows, ``blend``
      with several artists of equal ``T`` averages per token slot, and unequal
      ``T`` mean-pools (norm-preserving) each artist before averaging.
    """
    if not parsed or strength <= 0.0:
        return None, []
    if bias_mapping not in ("linear", "log"):
        raise ValueError(f"Unsupported bias mapping {bias_mapping!r}")

    slices = [_artist_token_slice(table, artist) for artist in parsed]
    weights = [float(artist.weight) for artist in parsed]

    def artist_bias(weight: float) -> float:
        # Match the prototype: overall strength multiplies each artist weight
        # before conversion to a MOSS key-logit bias. Native phrase weights in
        # the regular prompt keep their own independent rows and policy.
        effective_weight = weight * strength
        if not math.isfinite(effective_weight):
            raise ValueError("Combined Kromoss artist weight and strength must be finite")
        return bias_for(effective_weight, bias_mapping, 1.0) + float(extra_bias)

    if mode == "blend":
        if len(parsed) == 1:
            return slices[0], [artist_bias(weights[0])] * int(slices[0].shape[0])
        token_counts = {int(vectors.shape[0]) for vectors in slices}
        if len(token_counts) == 1:
            mixed = _norm_preserving_mix(torch.stack(slices, dim=0), weights)
            return mixed, [artist_bias(1.0)] * int(mixed.shape[0])
        pooled = []
        for vectors in slices:
            average_norm = vectors.norm(dim=-1).mean()
            mean = vectors.mean(dim=0, keepdim=True)
            pooled.append(mean * (average_norm / mean.norm(dim=-1, keepdim=True).clamp_min(1e-6)))
        mixed = _norm_preserving_mix(torch.cat(pooled, dim=0), weights)
        return mixed, [artist_bias(1.0)]
    if mode != "concat":
        raise ValueError(f"Unsupported artist mode {mode!r}; expected 'concat' or 'blend'")
    prefix = torch.cat(slices, dim=0)
    biases = [
        artist_bias(weight)
        for vectors, weight in zip(slices, weights)
        for _ in range(int(vectors.shape[0]))
    ]
    return prefix, biases


def _truthy(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return bool(value.any().item())
    return bool(value)


def _prepend(cond: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
    if cond.ndim == 2:
        return torch.cat((prefix.to(device=cond.device, dtype=cond.dtype), cond), dim=0)
    if cond.ndim == 3:
        expanded = prefix.to(device=cond.device, dtype=cond.dtype).unsqueeze(0).expand(cond.shape[0], -1, -1)
        return torch.cat((expanded, cond), dim=1)
    raise ValueError(f"Expected MOSS conditioning [L, D] or [B, L, D], got {tuple(cond.shape)}")


def apply_artist_prefix(
    conditioning: list[torch.Tensor] | dict[str, list],
    prefix: torch.Tensor,
    biases: list[float],
    *,
    length_comp: float = 0.0,
    ref_tokens: int = 0,
) -> list[torch.Tensor] | dict[str, list]:
    """Prepend prefix rows and merge their biases with native MOSS token weights."""
    is_dict = isinstance(conditioning, dict)
    crossattn = conditioning["crossattn"] if is_dict else conditioning
    old_weights = conditioning.get(TOKEN_WEIGHTS) if is_dict else None
    old_flags = conditioning.get(HAS_ATTENTION_BIAS, []) if is_dict else []
    old_engines = conditioning.get(PROMPT_WEIGHT_ENGINE, []) if is_dict else []

    lengths = []
    for cond in crossattn:
        if cond.ndim not in (2, 3) or cond.shape[-1] != prefix.shape[1]:
            raise ValueError(
                f"MOSS conditioning shape {tuple(cond.shape)} is incompatible with artist prefix {tuple(prefix.shape)}"
            )
        lengths.append(cond.shape[-2] if cond.ndim == 3 else cond.shape[0])
    item_biases = [
        [bias + prompt_length_bias(length, ref_tokens=ref_tokens, length_comp=length_comp) for bias in biases]
        for length in lengths
    ]
    needs_weights = old_weights is not None or any(abs(bias) > 0.0 for row in item_biases for bias in row)

    updated_crossattn: list[torch.Tensor] = []
    updated_weights: list[torch.Tensor] = []
    updated_flags: list[torch.Tensor] = []
    for index, cond in enumerate(crossattn):
        updated_crossattn.append(_prepend(cond, prefix))

        if needs_weights:
            sequence_length = lengths[index]
            if old_weights is None:
                rows = neutral_weights(sequence_length)
                had_bias = False
            else:
                rows = old_weights[index]
                if rows.ndim != 2 or rows.shape != (sequence_length, 2):
                    raise ValueError(
                        f"Native MOSS token-weight shape {tuple(rows.shape)} does not match conditioning length {sequence_length}"
                    )
                had_bias = _truthy(old_flags[index]) if index < len(old_flags) else has_attention_bias(rows)
                if index < len(old_engines) and old_engines[index] != "moss":
                    raise ValueError(f"Cannot mix Kromoss artist rows with {old_engines[index]!r} token weights")
            artist_rows = neutral_weights(len(biases)).to(device=rows.device, dtype=rows.dtype)
            if item_biases[index]:
                artist_rows[:, 1] = torch.tensor(item_biases[index], device=rows.device, dtype=rows.dtype)
            combined = torch.cat((artist_rows, rows), dim=0)
            updated_weights.append(combined)
            updated_flags.append(torch.tensor([had_bias or has_attention_bias(artist_rows)], dtype=torch.bool))

    if not is_dict and not needs_weights:
        return updated_crossattn

    result = dict(conditioning) if is_dict else {"crossattn": updated_crossattn}
    result["crossattn"] = updated_crossattn
    if needs_weights:
        result[TOKEN_WEIGHTS] = updated_weights
        result[HAS_ATTENTION_BIAS] = updated_flags
        result[PROMPT_WEIGHT_ENGINE] = ["moss"] * len(updated_crossattn)
    return result


@dataclass(frozen=True)
class ArtistPrompt:
    """Serializable per-job request attached only to MOSS positive conditioning.

    File I/O and parsing happen in ``apply`` so configuration errors propagate
    from the actual MOSS encoder instead of being swallowed by ScriptRunner.
    """

    embedding_file: str
    artists: str
    vocab_file: str = AUTO_VOCAB
    mode: str = "concat"
    strength: float = 1.0
    bias_mapping: str = "linear"
    length_comp: float = 0.0
    ref_tokens: int = 0
    unknown_artist: str = "warn_and_skip"
    directories: tuple[str, ...] = field(default_factory=lambda: tuple(str(path) for path in get_embedding_dirs()), repr=False)

    @staticmethod
    def _signature(path: Path | None) -> tuple[int, int] | None:
        if path is None:
            return None
        try:
            stat = path.stat()
            return stat.st_mtime_ns, stat.st_size
        except OSError:
            return None

    def cache_key(self) -> tuple:
        """Invalidate Forge's persistent cond cache when settings or files change."""
        emb_path = resolve_embedding_path(self.embedding_file, self.directories)
        vocab_path = resolve_vocab_path(self.vocab_file, self.directories)
        auto_vocab_key = None
        if emb_path is not None and vocab_path is None:
            # Resolve with the same priority as generation (sidecars, embedded
            # metadata, artists.json, then vocab_sha256 matches). Source + SHA
            # is the semantic cache key and covers fallback JSON edits too;
            # token_counts is included because the SHA does not cover it and a
            # patched sidecar can change row ownership without changing names.
            auto_vocab = load_vocab_for_embeddings(emb_path, extra_dirs=self.directories)
            if auto_vocab is not None:
                auto_vocab_key = (auto_vocab.path, auto_vocab.sha256, tuple(auto_vocab.token_counts))
        return (
            self.embedding_file,
            self.artists,
            self.vocab_file,
            self.mode,
            float(self.strength),
            self.bias_mapping,
            float(self.length_comp),
            int(self.ref_tokens),
            self.unknown_artist,
            self._signature(emb_path),
            self._signature(vocab_path),
            auto_vocab_key,
        )

    def apply(self, conditioning: list[torch.Tensor] | dict[str, list]):
        if not self.artists or not self.artists.strip() or float(self.strength) <= 0.0:
            return conditioning
        if not math.isfinite(float(self.strength)) or not math.isfinite(float(self.length_comp)):
            raise ValueError("Kromoss artist strength and length compensation must be finite numbers")
        if self.length_comp < 0.0 or not 0 <= int(self.ref_tokens) <= 512:
            raise ValueError("Invalid Kromoss length-compensation settings")

        emb_path = resolve_embedding_path(self.embedding_file, self.directories)
        if emb_path is None:
            raise FileNotFoundError(
                f"Kromoss artist table {self.embedding_file!r} was not found in models/embeddings. "
                "Place the .safetensors file there and use the extension's refresh button; files are never auto-downloaded."
            )
        vocab_path = resolve_vocab_path(self.vocab_file, self.directories)
        if self.vocab_file != AUTO_VOCAB and vocab_path is None:
            raise FileNotFoundError(f"Selected Kromoss vocabulary JSON {self.vocab_file!r} was not found")

        table, vocab = load_table_and_vocab(emb_path, vocab_path=vocab_path, extra_dirs=self.directories)
        parsed, _ = parse_artists(self.artists, vocab, unknown_mode=self.unknown_artist)
        if not parsed:
            return conditioning

        crossattn = conditioning["crossattn"] if isinstance(conditioning, dict) else conditioning
        if not crossattn:
            return conditioning
        prefix, biases = build_artist_prefix(
            table,
            parsed,
            mode=self.mode,
            strength=float(self.strength),
            bias_mapping=self.bias_mapping,
        )
        if prefix is None:
            return conditioning
        return apply_artist_prefix(
            conditioning,
            prefix,
            biases,
            length_comp=float(self.length_comp),
            ref_tokens=int(self.ref_tokens),
        )


def resolve_vocab_for_autocomplete(
    embedding_file: str,
    vocab_file: str = AUTO_VOCAB,
    directories: Iterable[str | os.PathLike] | None = None,
) -> VocabIndex | None:
    explicit = resolve_vocab_path(vocab_file, directories)
    if vocab_file and vocab_file != AUTO_VOCAB:
        return CACHE.get_vocab(explicit) if explicit is not None else None

    candidates = [embedding_file] if embedding_file else list_embedding_files(directories)[:1]
    for candidate in candidates:
        emb_path = resolve_embedding_path(candidate, directories)
        if emb_path is not None:
            vocab = load_vocab_for_embeddings(emb_path, extra_dirs=directories)
            if vocab is not None:
                return vocab
    for name, path in _relative_files(".json", directories):
        if Path(name).name == "artists.json":
            return CACHE.get_vocab(path)
    return None


def search_payload(file_param: str, vocab_param: str, query: str, limit: int = 25, directories=None) -> dict:
    try:
        vocab = resolve_vocab_for_autocomplete(file_param, vocab_param or AUTO_VOCAB, directories)
    except Exception as exc:
        return {"artists": [], "total": 0, "tokens": 0, "found": False, "error": str(exc)}
    if vocab is None:
        return {
            "artists": [],
            "total": 0,
            "tokens": 0,
            "found": False,
            "error": "No artist vocabulary JSON or embedded vocab_json was found for this table.",
        }
    return {
        "artists": search_artists(vocab, query, limit=limit),
        "total": len(vocab.artists),
        "tokens": vocab.total_tokens,
        "multi_token": any(count > 1 for count in vocab.token_counts),
        "found": True,
        "vocab_file": Path(vocab.path.split("#", 1)[0]).name,
    }


def info_payload(file_param: str, vocab_param: str = AUTO_VOCAB, directories=None) -> dict:
    payload = search_payload(file_param, vocab_param, "", limit=1, directories=directories)
    return {
        "found": payload["found"],
        "total": payload["total"],
        "tokens": payload.get("tokens", 0),
        "multi_token": payload.get("multi_token", False),
        "vocab_file": payload.get("vocab_file", ""),
        "error": payload.get("error", ""),
        "files": list_embedding_files(directories),
        "vocabs": list_vocab_files(directories),
    }
