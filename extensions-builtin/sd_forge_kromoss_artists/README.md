# Kromoss Artists (built-in)

Adds MOSS-Image / Kromoss support for the pure `[N, 4096]` Qwen3.5 artist prefix
embeddings published at
[`lodestones/kromoss-artist-embeddings`](https://huggingface.co/lodestones/kromoss-artist-embeddings).
Adapted from that repository's standalone ComfyUI custom node.

## Install files manually

No files are downloaded by VibeForge. Place a compatible table in Forge's
embeddings directory (`models/embeddings` by default, configurable with
`--embeddings-dir`):

```text
models/embeddings/
  artist_embeddings_nolora.safetensors
  artist_embeddings_nolora.json   # optional when vocab_json is embedded
```

Use the refresh button in **Kromoss Artists** after adding files. The dropdown
only lists safetensors containing a floating-point `[N, 4096]` `weight` tensor;
normal textual-inversion embeddings continue to use Forge's existing loader and
are never loaded by this extension.

Vocabulary resolution order is:

1. the explicitly selected **Vocabulary JSON**;
2. `<table-stem>.json` or `<table-stem>_artists.json` beside the table;
3. `vocab_json` embedded in the safetensors metadata;
4. a matching `artists.json` / `vocab_sha256` sidecar.

The JSON makes `@` autocomplete available and supplies the artist-to-row mapping.
An explicitly selected JSON is checked against the table row count and, when
present, its `vocab_sha256` metadata.

## Use in txt2img or img2img

1. Load a MOSS-Image / Kromoss checkpoint and its normal Qwen3.5 text encoder.
2. Open **Kromoss Artists** (this is the enable checkbox).
3. Select a local table and enter artists in **Artist tags**, for example:

   ```text
   @wlop:1.2, @yuumei:0.9, (@ruu (tksymkw):1.1)
   ```

4. Write the rest of the image description in the regular positive prompt as
   usual. Native `(phrase:weight)` markup in that prompt continues through the
   existing MOSS prompt-weight encoder. Artist weights are converted into
   separate prefix rows in the same native MOSS token-weight table, so prompt
   text and artist markup never pass through each other's parsers.

The negative prompt is never modified. Empty artist tags, zero strength, or a
non-MOSS model are strict no-ops. The extension uses the same positive
conditioning path in txt2img, img2img/inpainting, MOSS reference/edit mode, and
hires fix.
