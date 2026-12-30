"""Hermetic tests for the built-in Kromoss / MOSS artist embeddings extension."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from backend.args import args as _backend_args

_backend_args.cpu = True

ROOT = Path(__file__).resolve().parent.parent
EXTENSION = ROOT / "extensions-builtin" / "sd_forge_kromoss_artists"
if str(EXTENSION) not in sys.path:
    sys.path.insert(0, str(EXTENSION))

from lib_kromoss import artist_store  # noqa: E402
from lib_kromoss.artist_store import (  # noqa: E402
    AUTO_VOCAB,
    ArtistPrompt,
    ParsedArtist,
    apply_artist_prefix,
    build_artist_prefix,
    compute_vocab_sha256,
    info_payload,
    list_embedding_files,
    load_table_and_vocab,
    parse_artists,
    resolve_embedding_path,
    resolve_vocab_path,
    search_artists,
    search_payload,
)

from backend.text_processing.prompt_conditioning import (  # noqa: E402
    HAS_ATTENTION_BIAS,
    PROMPT_WEIGHT_ENGINE,
    TOKEN_WEIGHTS,
    neutral_weights,
)

ARTISTS = ["wlop", "yuumei", "ruu (tksymkw)", "cashier:3"]
COUNTS = {"wlop": 1200, "yuumei": 2400, "ruu (tksymkw)": 800, "cashier:3": 10}


def vocab_document(artists=None, token_counts=None):
    names = ARTISTS if artists is None else artists
    document = {
        "version": 1,
        "artists": names,
        "counts": {name: COUNTS.get(name, 1) for name in names},
        "sha256": compute_vocab_sha256(names),
    }
    if token_counts is not None:
        document["token_counts"] = list(token_counts)
    return document


def write_table(path: Path, *, embedded=True, table=None, metadata=None, artists=None, token_counts=None):
    names = ARTISTS if artists is None else artists
    if table is None:
        rows = sum(token_counts) if token_counts is not None else len(names)
        table = torch.zeros(rows, 4096, dtype=torch.float32)
        for row in range(rows):
            table[row].fill_(row + 1.0)
    document = vocab_document(names, token_counts=token_counts)
    meta = {"vocab_sha256": document["sha256"]}
    if embedded:
        meta["vocab_json"] = json.dumps(document)
    if metadata is not None:
        meta = metadata
    save_file({"weight": table.contiguous()}, str(path), metadata=meta)
    return table, document


@pytest.fixture
def local_models(tmp_path):
    table, document = write_table(tmp_path / "artist_embeddings_nolora.safetensors")
    return tmp_path, table, document


def make_prompt(root: Path, artists="@wlop", **kwargs):
    return ArtistPrompt(
        embedding_file=kwargs.pop("embedding_file", "artist_embeddings_nolora.safetensors"),
        artists=artists,
        directories=(str(root),),
        **kwargs,
    )


# region local files, vocabulary, and autocomplete API payloads


def test_dropdown_only_lists_compatible_local_moss_tables(local_models):
    root, _, _ = local_models
    save_file({"weight": torch.zeros(768)}, str(root / "ordinary_ti.safetensors"))
    save_file({"weight": torch.zeros(2, 2560)}, str(root / "other_architecture.safetensors"))
    save_file({"weight": torch.zeros(2, 4096, dtype=torch.int64)}, str(root / "integer_table.safetensors"))
    nested = root / "artifacts"
    nested.mkdir()
    write_table(nested / "k4.safetensors")

    assert list_embedding_files([root]) == [
        "artist_embeddings_nolora.safetensors",
        "artifacts/k4.safetensors",
    ]


def test_autocomplete_uses_embedded_vocab_without_downloading_json(local_models):
    root, _, _ = local_models
    payload = search_payload("artist_embeddings_nolora.safetensors", AUTO_VOCAB, "@wlo", directories=[root])
    assert payload["found"] is True
    assert payload["total"] == len(ARTISTS)
    assert payload["artists"] == [{"name": "wlop", "count": 1200}]


def test_optional_json_sidecar_and_explicit_json_enable_autocomplete(tmp_path):
    table_path = tmp_path / "table.safetensors"
    _, document = write_table(table_path, embedded=False, metadata={})
    # An unrelated JSON name is not guessed, but can be selected explicitly.
    custom = tmp_path / "custom_tags.json"
    custom.write_text(json.dumps(document), encoding="utf-8")
    assert search_payload("table.safetensors", AUTO_VOCAB, "@", directories=[tmp_path])["found"] is False
    explicit = search_payload("table.safetensors", "custom_tags.json", "@", limit=2, directories=[tmp_path])
    assert explicit["found"] is True
    assert [row["name"] for row in explicit["artists"]] == ["yuumei", "wlop"]

    custom.rename(tmp_path / "table.json")
    assert search_payload("table.safetensors", AUTO_VOCAB, "@yuu", directories=[tmp_path])["artists"][0]["name"] == "yuumei"

    # With vocab_sha256 in the header, even a differently named sidecar can be
    # matched automatically (useful for the live-growing upstream table).
    _, hashed_document = write_table(tmp_path / "hashed.safetensors", embedded=False, artists=["other_artist"])
    (tmp_path / "hourly_batch.json").write_text(json.dumps(hashed_document), encoding="utf-8")
    hashed = search_payload("hashed.safetensors", AUTO_VOCAB, "@oth", directories=[tmp_path])
    assert hashed["found"] is True and hashed["artists"][0]["name"] == "other_artist"


def test_file_resolution_cannot_escape_embeddings_directory(local_models, tmp_path_factory):
    root, _, _ = local_models
    outside = tmp_path_factory.mktemp("outside")
    write_table(outside / "secret.safetensors")
    (outside / "secret.json").write_text("{}", encoding="utf-8")
    assert resolve_embedding_path(str(outside / "secret.safetensors"), [root]) is None
    assert resolve_embedding_path("../secret.safetensors", [root / "artifacts"]) is None
    assert resolve_vocab_path(str(outside / "secret.json"), [root]) is None


def test_table_and_vocab_validation(local_models):
    root, _, _ = local_models
    request = make_prompt(root, "@wlop", vocab_file="missing.json")
    with pytest.raises(FileNotFoundError, match="vocabulary JSON"):
        request.apply([torch.zeros(4, 4096)])

    # Two artists without token_counts need exactly two rows; the table has four.
    bad_vocab = root / "bad.json"
    bad_vocab.write_text(json.dumps(vocab_document(["someone", "else"])), encoding="utf-8")
    with pytest.raises(ValueError, match="row mismatch"):
        make_prompt(root, "@wlop", vocab_file="bad.json").apply([torch.zeros(4, 4096)])

    wrong_sha = root / "wrong_sha.safetensors"
    _, document = write_table(wrong_sha, embedded=False, metadata={"vocab_sha256": "0" * 64})
    wrong_sha.with_suffix(".json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="vocab_sha256 mismatch"):
        ArtistPrompt(wrong_sha.name, "@wlop", directories=(str(root),)).apply([torch.zeros(4, 4096)])


def test_noop_does_not_even_require_an_embedding_file(local_models):
    root, _, _ = local_models
    cond = [torch.zeros(4, 4096)]
    assert make_prompt(root, "", embedding_file="missing.safetensors").apply(cond) is cond
    assert make_prompt(root, "@wlop", strength=0.0, embedding_file="missing.safetensors").apply(cond) is cond


# endregion

# region artist parser and prefix math


def test_parse_multiple_artists_weights_aliases_and_colons(local_models):
    root, _, _ = local_models
    vocab = artist_store.resolve_vocab_for_autocomplete("artist_embeddings_nolora.safetensors", directories=[root])
    parsed, unknown = parse_artists(
        "@WLOP:1.3\n@YuumEI:0.8, (@ruu (tksymkw):1.2), @cashier:3, @missing",
        vocab,
    )
    assert [(item.name, item.index, item.weight) for item in parsed] == [
        ("wlop", 0, 1.3),
        ("yuumei", 1, 0.8),
        ("ruu (tksymkw)", 2, 1.2),
        ("cashier:3", 3, 1.0),
    ]
    assert unknown == ["missing"]
    with pytest.raises(ValueError, match="Unknown artist"):
        parse_artists("@missing", vocab, unknown_mode="error")


def test_search_ranks_exact_prefix_substring_then_dataset_count(local_models):
    root, _, _ = local_models
    vocab = artist_store.resolve_vocab_for_autocomplete("artist_embeddings_nolora.safetensors", directories=[root])
    assert [row["name"] for row in search_artists(vocab, "", limit=3)] == ["yuumei", "wlop", "ruu (tksymkw)"]
    assert search_artists(vocab, "tksymkw")[0]["name"] == "ruu (tksymkw)"
    assert search_artists(vocab, "lop")[0]["name"] == "wlop"


def test_concat_and_blend_prefix_math(local_models):
    _, table, _ = local_models
    parsed = [ParsedArtist("a", "wlop", 0, 1.5), ParsedArtist("b", "yuumei", 1, 0.5)]
    concat, biases = build_artist_prefix(table, parsed, mode="concat", strength=1.0)
    assert torch.equal(concat, table[:2])
    assert biases == pytest.approx([1.0, -1.0])

    # Overall strength multiplies weight before the native MOSS bias conversion.
    _, strong_bias = build_artist_prefix(table, parsed[:1], strength=2.0)
    assert strong_bias[0] == pytest.approx(4.0)  # 2 * ((1.5 * 2) - 1)
    _, log_bias = build_artist_prefix(table, parsed[:1], strength=2.0, bias_mapping="log")
    assert log_bias[0] == pytest.approx(math.log(3.0))

    blended, blend_bias = build_artist_prefix(table, parsed, mode="blend", strength=1.2)
    expected = (table[0] * 1.5 + table[1] * 0.5) / 2.0
    expected *= ((table[0].norm() * 1.5 + table[1].norm() * 0.5) / 2.0) / expected.norm()
    assert torch.allclose(blended[0], expected)
    assert blend_bias == pytest.approx([0.4])


# endregion

# region multi-token artist tables

MULTI_ARTISTS = ["wlop", "yuumei", "ruu (tksymkw)", "cashier:3"]
MULTI_TOKEN_COUNTS = [4, 4, 4, 4]


def constant_rows(values: list[float]) -> torch.Tensor:
    table = torch.zeros(len(values), 4096, dtype=torch.float32)
    for row, value in enumerate(values):
        table[row].fill_(float(value))
    return table


def write_multi_token_table(root: Path, name="multi4.safetensors", **kwargs):
    return write_table(
        root / name,
        artists=MULTI_ARTISTS,
        token_counts=MULTI_TOKEN_COUNTS,
        **kwargs,
    )


def test_token_counts_lut_is_read_from_sidecar_and_embedded_vocab(tmp_path):
    table, document = write_multi_token_table(tmp_path, embedded=False, metadata={})
    (tmp_path / "multi4.json").write_text(json.dumps(document), encoding="utf-8")

    loaded, vocab = load_table_and_vocab(tmp_path / "multi4.safetensors", extra_dirs=[tmp_path])
    assert torch.equal(loaded, table)
    assert vocab.token_counts == MULTI_TOKEN_COUNTS
    assert vocab.offsets == [0, 4, 8, 12]
    assert vocab.total_tokens == 16

    # A dict LUT keyed by artist name is accepted too (upstream compatibility).
    document = vocab_document(MULTI_ARTISTS)
    document["token_counts"] = {name: 4 for name in MULTI_ARTISTS}
    (tmp_path / "multi4.json").write_text(json.dumps(document), encoding="utf-8")
    payload = info_payload("multi4.safetensors", AUTO_VOCAB, directories=[tmp_path])
    assert (payload["total"], payload["tokens"], payload["multi_token"]) == (4, 16, True)


def test_training_frontend_export_pair_loads(tmp_path):
    """Reproduce a `training-frontend` export: 4 artists x 4 tokens with both
    the embedded vocab_json and the `<stem>.json` sidecar of save_table()."""
    names = MULTI_ARTISTS
    token_counts = MULTI_TOKEN_COUNTS
    sha = compute_vocab_sha256(names)
    document = {
        "version": 1,
        "num_artists": len(names),
        "sha256": sha,
        "artists": names,
        "counts": {name: 7 for name in names},
        "token_counts": token_counts,
        "requires_lora": False,
        "updated_at": "2026-12-30T10:46:04Z",
    }
    table = constant_rows([1.0, 2.0, 3.0, 4.0] * 4)
    header = {
        "num_artists": str(len(names)),
        "total_tokens": str(sum(token_counts)),
        "requires_lora": "false",
        "updated_at": "2026-12-30T10:46:04Z",
        "vocab_sha256": sha,
        "vocab_json": json.dumps(document, separators=(",", ":")),
    }
    path = tmp_path / "moss-20261230-104604-step000081.safetensors"
    save_file({"weight": table.contiguous()}, str(path), metadata=header)
    path.with_suffix(".json").write_text(json.dumps(document, indent=2), encoding="utf-8")

    output = ArtistPrompt(path.name, "@wlop:1.2, @yuumei", directories=(str(tmp_path),)).apply([torch.zeros(6, 4096)])
    assert output["crossattn"][0].shape == (14, 4096)
    assert torch.equal(output["crossattn"][0][:8], table[:8])
    assert output[TOKEN_WEIGHTS][0][:8, 1].tolist() == pytest.approx([0.4] * 4 + [0.0] * 4)
    blended = ArtistPrompt(path.name, "@wlop, @yuumei", mode="blend", directories=(str(tmp_path),)).apply([torch.zeros(6, 4096)])
    assert blended[0].shape == (10, 4096)


def test_multi_token_table_prepends_every_artist_row(tmp_path):
    """4 artists x 4 tokens = 16 rows; the old loader rejected this as a mismatch."""
    table, document = write_multi_token_table(tmp_path, embedded=False, metadata={})
    (tmp_path / "multi4.json").write_text(json.dumps(document), encoding="utf-8")
    text = torch.randn(5, 4096)
    output = ArtistPrompt("multi4.safetensors", "@wlop", directories=(str(tmp_path),)).apply([text])
    assert isinstance(output, list)
    assert output[0].shape == (9, 4096)
    assert torch.equal(output[0][:4], table[0:4])
    assert torch.equal(output[0][4:], text)


def test_multi_token_artist_bias_covers_each_artist_row(tmp_path):
    table, _ = write_multi_token_table(tmp_path)
    native = neutral_weights(3)
    native[1, 1] = 2.0
    conditioning = {
        "crossattn": [torch.randn(3, 4096)],
        TOKEN_WEIGHTS: [native],
        HAS_ATTENTION_BIAS: [torch.tensor([True])],
        PROMPT_WEIGHT_ENGINE: ["moss"],
    }
    output = ArtistPrompt("multi4.safetensors", "@wlop:1.5, @yuumei:0.5", directories=(str(tmp_path),)).apply(conditioning)
    assert output["crossattn"][0].shape == (11, 4096)
    assert torch.equal(output["crossattn"][0][:8], table[0:8])
    rows = output[TOKEN_WEIGHTS][0]
    assert rows.shape == (11, 2)
    assert torch.equal(rows[:8, 0], torch.ones(8))
    assert rows[:4, 1].tolist() == pytest.approx([1.0] * 4)
    assert rows[4:8, 1].tolist() == pytest.approx([-1.0] * 4)
    assert torch.equal(rows[8:], native)
    assert bool(output[HAS_ATTENTION_BIAS][0].item()) is True


def test_multi_token_table_without_token_counts_explains_the_mismatch(tmp_path):
    save_file({"weight": torch.randn(16, 4096)}, str(tmp_path / "legacy.safetensors"), metadata={})
    (tmp_path / "legacy.json").write_text(json.dumps(vocab_document(MULTI_ARTISTS)), encoding="utf-8")
    with pytest.raises(ValueError, match="token_counts"):
        ArtistPrompt("legacy.safetensors", "@wlop", directories=(str(tmp_path),)).apply([torch.zeros(2, 4096)])


def test_stale_sidecar_without_token_counts_falls_back_to_embedded_vocab(tmp_path):
    table, _ = write_multi_token_table(tmp_path)
    # Same artists (so the sha256 agrees) but no token_counts: it cannot describe 16 rows.
    (tmp_path / "multi4.json").write_text(json.dumps(vocab_document(MULTI_ARTISTS)), encoding="utf-8")
    output = ArtistPrompt("multi4.safetensors", "@wlop", directories=(str(tmp_path),)).apply([torch.zeros(2, 4096)])
    assert output[0].shape == (6, 4096)
    assert torch.equal(output[0][:4], table[:4])


def test_single_artist_table_without_token_counts_owns_every_row(tmp_path):
    table = constant_rows([1.0, 2.0, 3.0, 4.0])
    save_file({"weight": table}, str(tmp_path / "solo.safetensors"), metadata={})
    (tmp_path / "solo.json").write_text(json.dumps(vocab_document(["wlop"])), encoding="utf-8")
    output = ArtistPrompt("solo.safetensors", "@wlop", directories=(str(tmp_path),)).apply([torch.zeros(2, 4096)])
    assert output[0].shape == (6, 4096)
    assert torch.equal(output[0][:4], table)


@pytest.mark.parametrize("token_counts", [[4, 4], [0, 4, 4, 4], "4"])
def test_invalid_token_counts_are_rejected(tmp_path, token_counts):
    document = vocab_document(MULTI_ARTISTS)
    document["token_counts"] = token_counts
    save_file({"weight": torch.randn(16, 4096)}, str(tmp_path / "broken.safetensors"), metadata={})
    (tmp_path / "broken.json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError):
        ArtistPrompt("broken.safetensors", "@wlop", directories=(str(tmp_path),)).apply([torch.zeros(2, 4096)])


def test_multi_token_concat_heterogeneous_counts_and_blend_semantics():
    table = constant_rows([1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 40.0, 50.0])
    wlop = ParsedArtist("@wlop:1.5", "wlop", 0, 1.5, offset=0, num_tokens=3)
    yuumei = ParsedArtist("@yuumei", "yuumei", 1, 1.0, offset=3, num_tokens=5)

    prefix, biases = build_artist_prefix(table, [wlop, yuumei], mode="concat")
    assert prefix.shape == (8, 4096)
    assert torch.equal(prefix, table)
    assert biases == pytest.approx([1.0] * 3 + [0.0] * 5)

    # Uniform token counts blend per slot: [1,2,3,4] with [10,20,30,40] at equal
    # weights stays exactly halfway, which proves the slot alignment.
    uniform = constant_rows([1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0])
    first = ParsedArtist("@a", "a", 0, 1.0, offset=0, num_tokens=4)
    second = ParsedArtist("@b", "b", 1, 1.0, offset=4, num_tokens=4)
    blended, blend_bias = build_artist_prefix(uniform, [first, second], mode="blend")
    assert blended.shape == (4, 4096)
    assert blended[:, 0].tolist() == pytest.approx([5.5, 11.0, 16.5, 22.0])
    assert blend_bias == pytest.approx([0.0] * 4)

    # Mixed token counts mean-pool (norm-preserving) each artist, then blend:
    # [1, 2] -> mean 1.5 (norm ratio 1), [3, 4, 10] -> mean 17/3 (norm ratio 1).
    mixed_table = constant_rows([1.0, 2.0, 3.0, 4.0, 10.0])
    two = ParsedArtist("@two", "two", 0, 1.0, offset=0, num_tokens=2)
    three = ParsedArtist("@three", "three", 1, 1.0, offset=2, num_tokens=3)
    mixed, mixed_bias = build_artist_prefix(mixed_table, [two, three], mode="blend")
    assert mixed.shape == (1, 4096)
    assert mixed[0, 0] == pytest.approx((1.5 + 17.0 / 3.0) / 2.0)
    assert mixed_bias == pytest.approx([0.0])


def test_single_artist_blend_keeps_its_exact_token_rows():
    table = constant_rows([1.0, 2.0, 3.0, 4.0])
    artist = ParsedArtist("@wlop:0.5", "wlop", 0, 0.5, offset=0, num_tokens=4)
    prefix, biases = build_artist_prefix(table, [artist], mode="blend")
    assert torch.equal(prefix, table)
    assert biases == pytest.approx([-1.0] * 4)


def test_multi_token_cache_key_tracks_token_counts(tmp_path):
    _, document = write_multi_token_table(tmp_path, embedded=False, metadata={})
    sidecar = tmp_path / "multi4.json"
    sidecar.write_text(json.dumps(document), encoding="utf-8")
    request = ArtistPrompt("multi4.safetensors", "@wlop", directories=(str(tmp_path),))
    original = request.cache_key()
    patched = dict(document, token_counts=[1, 1, 1, 1])
    sidecar.write_text(json.dumps(patched), encoding="utf-8")
    # The file content changes but the artists (and therefore the sha256) do not.
    stat = sidecar.stat()
    os.utime(sidecar, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    changed = request.cache_key()
    assert changed != original
    assert changed[-1][-1] == (1, 1, 1, 1)


def test_parse_artists_attaches_offsets_and_token_counts(tmp_path):
    write_multi_token_table(tmp_path)
    vocab = artist_store.resolve_vocab_for_autocomplete("multi4.safetensors", directories=[tmp_path])
    parsed, unknown = parse_artists("@cashier:3, @wlop:1.2", vocab)
    assert unknown == []
    assert [(item.name, item.offset, item.num_tokens) for item in parsed] == [
        ("cashier:3", 12, 4),
        ("wlop", 0, 4),
    ]


# endregion

# region native prompt-weight compatibility and conditioning pipeline


def test_neutral_artist_prefix_preserves_bare_conditioning_contract(local_models):
    root, table, _ = local_models
    original = torch.randn(5, 4096)
    original_clone = original.clone()
    output = make_prompt(root, "@wlop").apply([original])
    assert isinstance(output, list)
    assert output[0].shape == (6, 4096)
    assert torch.equal(output[0][0], table[0])
    assert torch.equal(output[0][1:], original)
    assert torch.equal(original, original_clone)


def test_artist_bias_and_native_prompt_weights_share_rows_without_overwriting(local_models):
    root, table, _ = local_models
    text = torch.randn(4, 4096)
    native = neutral_weights(4)
    native[1, 1] = 2.0  # regular (phrase:2)
    native[2, 0] = 0.0  # regular (phrase:0)
    native_clone = native.clone()
    conditioning = {
        "crossattn": [text],
        TOKEN_WEIGHTS: [native],
        HAS_ATTENTION_BIAS: [torch.tensor([True])],
        PROMPT_WEIGHT_ENGINE: ["moss"],
    }

    output = make_prompt(root, "@wlop:1.5, @yuumei").apply(conditioning)
    assert output["crossattn"][0].shape == (6, 4096)
    assert torch.equal(output["crossattn"][0][:2], table[:2])
    rows = output[TOKEN_WEIGHTS][0]
    assert rows.shape == (6, 2)
    assert torch.equal(rows[:2, 0], torch.ones(2))
    assert rows[0, 1] == pytest.approx(1.0)
    assert rows[1, 1] == pytest.approx(0.0)
    assert torch.equal(rows[2:], native_clone)
    assert torch.equal(native, native_clone)
    assert bool(output[HAS_ATTENTION_BIAS][0].item()) is True
    assert output[PROMPT_WEIGHT_ENGINE] == ["moss"]


def test_weighted_artist_creates_indexable_native_moss_metadata(local_models):
    root, _, _ = local_models
    output = make_prompt(root, "(@wlop:1.5)").apply([torch.zeros(3, 4096), torch.zeros(3, 4096)])
    assert isinstance(output, dict)
    for index in range(2):
        item = {key: value[index] for key, value in output.items()}
        assert item["crossattn"].shape == (4, 4096)
        assert item[TOKEN_WEIGHTS].shape == (4, 2)
        assert item[TOKEN_WEIGHTS][0, 1] == pytest.approx(1.0)
        assert item[HAS_ATTENTION_BIAS].shape == (1,)
        assert item[PROMPT_WEIGHT_ENGINE] == "moss"

    from modules.prompt_parser import stack_conditioning

    stacked = stack_conditioning([{key: value[index] for key, value in output.items()} for index in range(2)])
    assert stacked[TOKEN_WEIGHTS].shape == (2, 4, 2)
    assert bool(stacked[HAS_ATTENTION_BIAS]) is True


def test_native_weights_are_padded_even_when_artist_weight_is_neutral(local_models):
    root, _, _ = local_models
    native = neutral_weights(2)
    native[0, 1] = 3.0
    output = apply_artist_prefix(
        {
            "crossattn": [torch.zeros(2, 4096)],
            TOKEN_WEIGHTS: [native],
            HAS_ATTENTION_BIAS: [torch.tensor([True])],
            PROMPT_WEIGHT_ENGINE: ["moss"],
        },
        torch.ones(1, 4096),
        [0.0],
    )
    assert torch.equal(output[TOKEN_WEIGHTS][0][0], torch.tensor([1.0, 0.0]))
    assert torch.equal(output[TOKEN_WEIGHTS][0][1:], native)


def test_length_compensation_is_computed_per_schedule_item(local_models):
    root, _, _ = local_models
    output = make_prompt(root, "@wlop", length_comp=0.5, ref_tokens=4).apply(
        [torch.zeros(4, 4096), torch.zeros(16, 4096)]
    )
    assert output[TOKEN_WEIGHTS][0][0, 1] == pytest.approx(0.0)
    assert output[TOKEN_WEIGHTS][1][0, 1] == pytest.approx(0.5 * math.log(4.0))


def test_sd_conditioning_copies_artist_request_through_schedules_and_and(local_models):
    root, _, _ = local_models
    from modules.prompt_parser import (
        SdConditioning,
        get_learned_conditioning_prompt_schedules,
        get_multicond_prompt_list,
    )

    request = make_prompt(root, "@wlop")
    prompts = SdConditioning(["a [red:blue:2] cat AND dog"], width=1024, moss_artist_embeddings=request)
    _indexes, flattened, _ = get_multicond_prompt_list(prompts)
    assert flattened.moss_artist_embeddings is request
    scheduled = SdConditioning([text for _step, text in get_learned_conditioning_prompt_schedules(flattened, 4)[0]], copy_from=flattened)
    assert scheduled.moss_artist_embeddings is request


def test_moss_engine_combines_real_qwen_weight_contract_with_artists(local_models, monkeypatch):
    root, _, _ = local_models
    from backend.diffusion_engine.moss_image import MOSSImage
    from backend.text_processing.moss_image_engine import Qwen359BEngine
    from backend.text_processing.prompt_conditioning import build_token_weights
    from modules.prompt_parser import SdConditioning

    # Run the real Qwen359BEngine.__call__ parser/metadata path with a tiny
    # deterministic encoder, so native (red:2) and artist markup meet exactly as
    # they do in MOSSImage._conditioning.
    qwen = Qwen359BEngine.__new__(Qwen359BEngine)
    encoded = []

    def fake_encode(clean_text, images, terms):
        encoded.append((clean_text, bool(terms)))
        weights = build_token_weights([{1: 2.0}], 3, engine="moss") if terms else None
        value = -1.0 if clean_text == "bad" else 0.0
        return torch.full((1, 3, 4096), value), weights

    monkeypatch.setattr(qwen, "_encode", fake_encode)
    model = MOSSImage.__new__(MOSSImage)
    model.text_processing_engine_qwen = qwen
    request = make_prompt(root, "@wlop:1.5")
    positive = model._conditioning(SdConditioning(["a (red:2) cat"], moss_artist_embeddings=request))
    assert encoded[-1] == ("a red cat", True)
    assert positive["crossattn"][0].shape == (4, 4096)
    assert positive[TOKEN_WEIGHTS][0][0, 1] == pytest.approx(1.0)  # artist
    assert positive[TOKEN_WEIGHTS][0][2, 1] == pytest.approx(2.0)  # shifted native phrase row

    negative_input = SdConditioning(["bad"], is_negative_prompt=True, moss_artist_embeddings=request)
    negative = model._conditioning(negative_input)
    assert encoded[-1] == ("bad", False)
    assert isinstance(negative, list)
    assert negative[0].shape == (3, 4096)
    assert torch.equal(negative[0], torch.full((3, 4096), -1.0))


def test_moss_reference_img2img_path_keeps_artist_prefix(local_models, monkeypatch):
    root, _, _ = local_models
    from backend.args import dynamic_args
    from backend.diffusion_engine.moss_image import MOSSImage
    from modules.prompt_parser import SdConditioning

    model = MOSSImage.__new__(MOSSImage)
    seen_images = []

    def fake_qwen(texts, images, apply_prompt_weights):
        seen_images.append(len(images))
        return [torch.zeros(3 + len(images), 4096) for _ in texts]

    model.text_processing_engine_qwen = fake_qwen
    model.encode_vision = lambda image: (torch.zeros(1), torch.zeros(1))
    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    monkeypatch.setattr(dynamic_args, "moss_ref_kv", None)
    output = model.get_learned_conditioning_with_image(
        SdConditioning(["edit this"], moss_artist_embeddings=make_prompt(root, "@wlop")),
        [torch.zeros(1)],
        "index_timestep_zero_text_start",
        True,
    )
    assert seen_images == [1]
    assert output[0].shape == (5, 4096)


# endregion

# region cache invalidation, architecture guard, and both UI tabs


def ensure_webui_options():
    """Mirror the lightweight options part of WebUI startup for module imports."""
    from modules import shared

    if shared.opts is None:
        if not hasattr(shared.cmd_opts, "disable_preset"):
            shared.cmd_opts.disable_preset = []
        from modules import options, shared_options

        shared.options_templates = shared_options.options_templates
        shared.opts = options.Options(shared_options.options_templates, shared_options.restricted_opts)


@pytest.fixture(scope="module")
def ui_module():
    # The application initializes processing before extension scripts; doing the
    # same avoids A1111's images/upscaler import cycle in a fresh test process.
    ensure_webui_options()
    from modules import (
        processing,  # noqa: F401
        script_loading,
    )

    return script_loading.load_module(str(EXTENSION / "scripts" / "kromoss_artists.py"))


def process_with_defaults(script, p, **overrides):
    values = dict(
        enable=True,
        embedding="artist_embeddings_nolora.safetensors",
        vocabulary=AUTO_VOCAB,
        artists="@wlop",
        strength=1.0,
        mode="concat",
        bias_mapping="linear",
        length_comp=0.0,
        ref_tokens=0,
        unknown_artist="warn_and_skip",
    )
    values.update(overrides)
    script.process(p, **values)


def test_accidental_activation_on_other_architectures_is_a_strict_noop(ui_module, monkeypatch):
    monkeypatch.setattr(artist_store.CACHE, "get_table", lambda path: pytest.fail("non-MOSS job opened an artist table"))
    script = ui_module.KromossArtists()
    p = types.SimpleNamespace(sd_model=object(), prompt="a (red:2) cat", extra_generation_params={})
    process_with_defaults(script, p, embedding="does-not-exist.safetensors")
    assert p.moss_artist_embeddings is None
    assert p.extra_generation_params == {}
    assert p.prompt == "a (red:2) cat"


def test_moss_process_keeps_regular_prompt_separate_and_records_infotext(ui_module, local_models, monkeypatch):
    root, _, _ = local_models
    from backend.diffusion_engine.moss_image import MOSSImage

    monkeypatch.setattr(ui_module, "get_embedding_dirs", lambda: [root])
    script = ui_module.KromossArtists()
    p = types.SimpleNamespace(sd_model=MOSSImage.__new__(MOSSImage), prompt="a (red:2) cat", extra_generation_params={})
    process_with_defaults(script, p, artists="(@wlop:1.5)")
    assert isinstance(p.moss_artist_embeddings, ArtistPrompt)
    assert p.prompt == "a (red:2) cat"
    assert p.extra_generation_params["Kromoss Artists"] == "(@wlop:1.5)"
    assert p.extra_generation_params["Kromoss Artist Strength"] == 1.0


def test_cache_key_changes_with_settings_and_live_table_updates(local_models):
    root, table, _ = local_models
    request = make_prompt(root, "@wlop")
    original = request.cache_key()
    assert request.cache_key() == original
    assert make_prompt(root, "@wlop:1.1").cache_key() != original

    path = root / "artist_embeddings_nolora.safetensors"
    stat = path.stat()
    save_file({"weight": (table + 1).contiguous()}, str(path), metadata=artist_store.read_safetensors_meta(path))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert request.cache_key() != original


def test_cache_key_tracks_fallback_and_sha_matched_vocabularies(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    write_table(nested / "fallback.safetensors", embedded=False, metadata={}, artists=["wlop"])
    fallback = tmp_path / "artists.json"
    fallback.write_text(json.dumps(vocab_document(["wlop"])), encoding="utf-8")
    request = ArtistPrompt("nested/fallback.safetensors", "@wlop", directories=(str(tmp_path),))
    original = request.cache_key()
    fallback.write_text(json.dumps(vocab_document(["other"])), encoding="utf-8")
    assert request.cache_key() != original

    fallback.unlink()
    _, document = write_table(tmp_path / "hashed.safetensors", embedded=False, artists=["other"])
    matched = tmp_path / "hourly_batch.json"
    matched.write_text(json.dumps(document), encoding="utf-8")
    hashed = ArtistPrompt("hashed.safetensors", "@other", directories=(str(tmp_path),))
    key = hashed.cache_key()
    assert key[-1] == (str(matched.resolve()), document["sha256"], (1,))
    matched.unlink()
    assert hashed.cache_key()[-1] is None


def test_processing_cond_cache_includes_artist_key_only_for_positive_prompts(local_models, monkeypatch):
    root, _, _ = local_models
    ensure_webui_options()
    from modules import processing
    from modules.prompt_parser import SdConditioning

    monkeypatch.setattr(processing.sd_models.model_data, "forge_loading_parameters", {})
    request = make_prompt(root, "@wlop")
    state = types.SimpleNamespace(
        width=1024,
        height=1024,
        distilled_cfg_scale=None,
        hr_distilled_cfg=None,
        moss_artist_embeddings=request,
    )
    positive = SdConditioning(["cat"], moss_artist_embeddings=request)
    first = processing.StableDiffusionProcessing.cached_params(state, positive, 20, {}, None)
    assert first[-1] == request.cache_key()
    assert processing.StableDiffusionProcessing.cached_params(state, positive, 20, {}, None) == first

    state.moss_artist_embeddings = make_prompt(root, "@wlop:1.2")
    assert processing.StableDiffusionProcessing.cached_params(state, positive, 20, {}, None) != first
    negative = SdConditioning(["bad"], is_negative_prompt=True)
    assert processing.StableDiffusionProcessing.cached_params(state, negative, 20, {}, None)[-1] is None


def test_base_and_hires_conditioning_receive_request_but_negatives_do_not(local_models, monkeypatch):
    root, _, _ = local_models
    ensure_webui_options()
    from modules import processing

    request = make_prompt(root, "@wlop")
    seen = []

    def capture(function, prompts, *args):
        seen.append((prompts.is_negative_prompt, getattr(prompts, "moss_artist_embeddings", None)))
        return None

    monkeypatch.setattr(processing.sd_samplers, "find_sampler_config", lambda _name: None)
    base = types.SimpleNamespace(
        prompts=["cat"],
        negative_prompts=["bad"],
        width=1024,
        height=1024,
        distilled_cfg_scale=1.0,
        sampler_name="Euler",
        steps=20,
        cfg_scale=5.0,
        moss_artist_embeddings=request,
        extra_network_data={},
        cached_uc=[None, None],
        cached_c=[None, None],
        get_conds_with_caching=capture,
    )
    processing.StableDiffusionProcessing.setup_conds(base)
    assert seen == [(True, None), (False, request)]

    seen.clear()
    hr = types.SimpleNamespace(
        hr_c=None,
        hr_prompts=["cat"],
        hr_negative_prompts=["bad"],
        hr_upscale_to_x=2048,
        hr_upscale_to_y=2048,
        hr_distilled_cfg=1.0,
        hr_sampler_name=None,
        sampler_name="Euler",
        hr_second_pass_steps=20,
        steps=20,
        firstpass_steps=20,
        hr_cfg=5.0,
        moss_artist_embeddings=request,
        hr_extra_network_data={},
        cached_hr_uc=[None, None],
        cached_uc=[None, None],
        cached_hr_c=[None, None],
        cached_c=[None, None],
        get_conds_with_caching=capture,
    )
    processing.StableDiffusionProcessingTxt2Img.calculate_hr_conds(hr)
    assert seen == [(True, None), (False, request)]


def test_vocab_status_reports_multi_token_totals(ui_module, tmp_path, monkeypatch):
    write_multi_token_table(tmp_path)
    monkeypatch.setattr(artist_store, "get_embedding_dirs", lambda: [tmp_path])
    status = ui_module.vocab_status("multi4.safetensors", AUTO_VOCAB)
    assert "4 artists" in status
    assert "16 prefix tokens" in status

    # The single-token format keeps the original, shorter status line.
    write_table(tmp_path / "single.safetensors")
    status = ui_module.vocab_status("single.safetensors", AUTO_VOCAB)
    assert "prefix tokens" not in status


@pytest.mark.parametrize("is_img2img", [False, True])
def test_extension_ui_is_built_in_txt2img_and_img2img(ui_module, local_models, monkeypatch, is_img2img):
    import gradio as gr

    root, _, _ = local_models
    monkeypatch.setattr(ui_module, "list_embedding_files", lambda: ["artist_embeddings_nolora.safetensors"])
    monkeypatch.setattr(ui_module, "list_vocab_files", lambda: [])
    monkeypatch.setattr(ui_module, "vocab_status", lambda *_args: "ready")
    script = ui_module.KromossArtists()
    script.is_img2img = is_img2img
    script.is_txt2img = not is_img2img
    tab = "img2img" if is_img2img else "txt2img"

    with gr.Blocks():
        controls = script.ui(is_img2img)

    assert script.show(is_img2img) is ui_module.scripts.AlwaysVisible
    assert len(controls) == 10
    artists = controls[3]
    assert artists.elem_id == f"script_{tab}_kromoss_artists_artists"
    assert "prompt" not in (artists.elem_classes or [])
    assert [choice[1] for choice in controls[1].choices] == ["artist_embeddings_nolora.safetensors"]
    assert controls[2].value == AUTO_VOCAB


def test_http_autocomplete_routes(ui_module, local_models, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    root, _, _ = local_models
    monkeypatch.setattr(artist_store, "get_embedding_dirs", lambda: [root])
    app = FastAPI()
    ui_module.kromoss_artists_api(None, app)
    client = TestClient(app)
    response = client.get("/internal/kromoss_artists/search", params={"file": "artist_embeddings_nolora.safetensors", "q": "@yuu"})
    assert response.status_code == 200
    assert response.json()["artists"] == [{"name": "yuumei", "count": 2400}]
    info = client.get("/internal/kromoss_artists/info", params={"file": "artist_embeddings_nolora.safetensors"}).json()
    assert info["found"] is True and info["total"] == len(ARTISTS)


# endregion

# region JavaScript autocomplete parser


NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="Node.js is required for autocomplete tests")
def test_artist_autocomplete_token_parser_and_weight_preservation():
    script = f"""
    const m = require({json.dumps(str(EXTENSION / 'javascript' / 'artist_autocomplete.js'))});
    const first = m.activeArtistToken('@wlo', 4);
    const inserted = m.insertArtistSuggestion('@wlo', first, 'wlop');
    const multi = m.activeArtistToken('@wlop, @yuu', 12);
    const paren = m.activeArtistToken('(@ru', 4);
    const parenInserted = m.insertArtistSuggestion('(@ru', paren, 'ruu (tksymkw)');
    const weighted = m.activeArtistToken('@w:1.3', 2);
    const weightedInserted = m.insertArtistSuggestion('@w:1.3', weighted, 'wlop');
    console.log(JSON.stringify({{
      first, inserted, multi, parenInserted, weightedInserted,
      editingWeight: m.activeArtistToken('@wlop:1.', 8),
      plainPrompt: m.activeArtistToken('a (cat:2)', 5),
    }}));
    """
    result = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    assert output["first"]["query"] == "wlo"
    assert output["inserted"]["text"] == "@wlop, "
    assert output["multi"]["query"] == "yuu"
    assert output["parenInserted"]["text"] == "(@ruu (tksymkw):1.0), "
    assert output["weightedInserted"]["text"] == "@wlop:1.3, "
    assert output["editingWeight"] is None
    assert output["plainPrompt"] is None


def test_javascript_and_css_are_discoverable_as_builtin_assets():
    # Keep this independent of startup order; these are the exact conventional
    # paths used by modules.scripts.list_scripts/list_files_with_name.
    assert (EXTENSION / "javascript" / "artist_autocomplete.js").is_file()
    assert (EXTENSION / "style.css").is_file()
    source = (EXTENSION / "javascript" / "artist_autocomplete.js").read_text(encoding="utf-8")
    assert '"txt2img", "img2img"' in source
    assert "/internal/kromoss_artists/search" in source


# endregion
