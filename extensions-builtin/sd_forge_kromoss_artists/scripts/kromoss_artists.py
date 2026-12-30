"""Built-in MOSS-Image / Kromoss pure artist prefix embeddings.

The regular positive prompt remains untouched. Artist tags live in their own
box and are injected into MOSS conditioning after Qwen3.5 encoding.
"""

from __future__ import annotations

import html

import gradio as gr
from lib_kromoss.artist_store import (
    AUTO_VOCAB,
    ArtistPrompt,
    get_embedding_dirs,
    info_payload,
    list_embedding_files,
    list_vocab_files,
    search_payload,
)

from backend.diffusion_engine.moss_image import MOSSImage
from modules import scripts
from modules.infotext_utils import PasteField
from modules.script_callbacks import on_app_started
from modules.ui_common import refresh_symbol
from modules.ui_components import InputAccordion, ToolButton

INFO = (
    "<b>MOSS-Image / Kromoss only.</b> Uses local <code>[N, 4096]</code> artist tables from "
    "<code>models/embeddings</code>; nothing is downloaded. Other model architectures are ignored."
)


def preferred_embedding(files: list[str]) -> str | None:
    if "artist_embeddings_nolora.safetensors" in files:
        return "artist_embeddings_nolora.safetensors"
    return files[0] if files else None


def refresh_choices(selected_file: str | None, selected_vocab: str | None):
    files = list_embedding_files()
    vocabs = list_vocab_files()
    file_value = selected_file if selected_file in files else preferred_embedding(files)
    vocab_value = selected_vocab if selected_vocab == AUTO_VOCAB or selected_vocab in vocabs else AUTO_VOCAB
    return gr.update(choices=files, value=file_value), gr.update(choices=[AUTO_VOCAB, *vocabs], value=vocab_value)


def vocab_status(embedding_file: str | None, vocab_file: str | None) -> str:
    if not embedding_file and (not vocab_file or vocab_file == AUTO_VOCAB):
        return "<small>No compatible artist table found in <code>models/embeddings</code>.</small>"
    info = info_payload(embedding_file or "", vocab_file or AUTO_VOCAB)
    if info["found"]:
        source = "embedded vocabulary" if info["vocab_file"] == (embedding_file or "").rsplit("/", 1)[-1] else info["vocab_file"]
        label = f"{info['total']:,} artists"
        if info.get("multi_token"):
            label += f", {info.get('tokens', 0):,} prefix tokens"
        return f"<small>Vocabulary ready: <b>{label}</b> ({html.escape(source)}). Type <code>@</code> for suggestions.</small>"
    return f"<small>{html.escape(info['error'])} Generation also needs a vocabulary to resolve artist names.</small>"


class KromossArtists(scripts.Script):
    sorting_priority = 2027

    def title(self):
        return "Kromoss Artists"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        files = list_embedding_files()
        vocabs = list_vocab_files()
        with InputAccordion(value=False, label=self.title(), elem_id=self.elem_id("accordion")) as enable:
            gr.HTML(INFO)
            with gr.Row():
                embedding = gr.Dropdown(
                    label="Artist embedding table",
                    choices=files,
                    value=preferred_embedding(files),
                    elem_id=self.elem_id("embedding"),
                    info="Compatible .safetensors tables only; ordinary textual inversions are not listed.",
                    scale=10,
                )
                refresh = ToolButton(value=refresh_symbol, elem_id=self.elem_id("refresh"), tooltip="Refresh local artist tables and JSON files")
            vocabulary = gr.Dropdown(
                label="Vocabulary JSON (optional)",
                choices=[AUTO_VOCAB, *vocabs],
                value=AUTO_VOCAB,
                elem_id=self.elem_id("vocabulary"),
                info="Used for @ autocomplete and artist-name lookup. Auto checks a matching sidecar, then embedded vocab_json.",
            )
            status = gr.HTML(vocab_status(preferred_embedding(files), AUTO_VOCAB), elem_id=self.elem_id("status"))
            artists = gr.Textbox(
                label="Artist tags",
                value="",
                lines=2,
                max_lines=4,
                placeholder="@wlop, @yuumei:0.9, (@ruu (tksymkw):1.2)",
                info="Comma/newline separated. Type @ for autocomplete. Weights use @name:1.2 or (@name:1.2); the regular prompt keeps native (phrase:weight).",
                elem_id=self.elem_id("artists"),
            )
            with gr.Row():
                strength = gr.Slider(
                    minimum=0.0,
                    maximum=4.0,
                    value=1.0,
                    step=0.05,
                    label="Artist strength",
                    info="0 disables injection; 1 is the trained strength. Combines with per-artist weights via MOSS attention bias.",
                )
                mode = gr.Dropdown(
                    choices=["concat", "blend"],
                    value="concat",
                    label="Multiple artists",
                    info="concat keeps every prefix token of each artist; blend makes one norm-preserving weighted token per slot.",
                )
            with gr.Accordion("Advanced", open=False):
                with gr.Row():
                    bias_mapping = gr.Dropdown(
                        choices=["linear", "log"],
                        value="linear",
                        label="Artist bias mapping",
                        info="linear: 2 * (weight * strength - 1); log: log(weight * strength). Does not change regular-prompt weights.",
                    )
                    unknown_artist = gr.Dropdown(
                        choices=["warn_and_skip", "error"],
                        value="warn_and_skip",
                        label="Unknown artist",
                    )
                with gr.Row():
                    length_comp = gr.Slider(
                        minimum=0.0,
                        maximum=2.0,
                        value=0.0,
                        step=0.05,
                        label="Long-prompt compensation",
                        info="0 is disabled. Adds length_comp * log(L / reference) to artist attention on long prompts.",
                    )
                    ref_tokens = gr.Slider(
                        minimum=0,
                        maximum=512,
                        value=0,
                        step=8,
                        label="Reference token count",
                        info="0 uses the training baseline of 64 tokens.",
                    )

        refresh.click(fn=refresh_choices, inputs=[embedding, vocabulary], outputs=[embedding, vocabulary], queue=False, show_progress=False).then(
            fn=vocab_status, inputs=[embedding, vocabulary], outputs=[status], queue=False, show_progress=False
        )
        for component in (embedding, vocabulary):
            component.change(fn=vocab_status, inputs=[embedding, vocabulary], outputs=[status], queue=False, show_progress=False)

        self.infotext_fields = [
            PasteField(enable, lambda data: "Kromoss Artists" in data, api="kromoss_artists"),
            PasteField(embedding, "Kromoss Artist Embedding", api="kromoss_artist_embedding"),
            PasteField(vocabulary, "Kromoss Artist Vocabulary", api="kromoss_artist_vocabulary"),
            PasteField(artists, "Kromoss Artists", api="kromoss_artist_tags"),
            PasteField(strength, "Kromoss Artist Strength", api="kromoss_artist_strength"),
            PasteField(mode, "Kromoss Artist Mode", api="kromoss_artist_mode"),
            PasteField(bias_mapping, "Kromoss Artist Bias", api="kromoss_artist_bias"),
            PasteField(length_comp, "Kromoss Artist Length Comp", api="kromoss_artist_length_comp"),
            PasteField(ref_tokens, "Kromoss Artist Ref Tokens", api="kromoss_artist_ref_tokens"),
            PasteField(unknown_artist, "Kromoss Artist Unknown", api="kromoss_artist_unknown"),
        ]
        self.paste_field_names = [field.label for field in self.infotext_fields if field.label]

        return [enable, embedding, vocabulary, artists, strength, mode, bias_mapping, length_comp, ref_tokens, unknown_artist]

    def process(
        self,
        p,
        enable: bool,
        embedding: str | None,
        vocabulary: str,
        artists: str,
        strength: float,
        mode: str,
        bias_mapping: str,
        length_comp: float,
        ref_tokens: int,
        unknown_artist: str,
    ):
        # Clear state on every job, including after switching away from MOSS.
        p.moss_artist_embeddings = None
        if not enable or not artists or not artists.strip():
            return

        # A concrete engine check, rather than a UI preset or global flag, makes
        # accidental activation on SD/Flux/Krea/etc. a strict no-op. In
        # particular, do not even open the selected files for other models.
        if not isinstance(p.sd_model, MOSSImage):
            return
        if float(strength) <= 0.0:
            return

        request = ArtistPrompt(
            embedding_file=embedding or "",
            artists=artists,
            vocab_file=vocabulary or AUTO_VOCAB,
            mode=mode,
            strength=float(strength),
            bias_mapping=bias_mapping,
            length_comp=float(length_comp),
            ref_tokens=int(ref_tokens),
            unknown_artist=unknown_artist,
            directories=tuple(str(path) for path in get_embedding_dirs()),
        )
        p.moss_artist_embeddings = request
        p.extra_generation_params.update(
            {
                "Kromoss Artist Embedding": embedding or "",
                "Kromoss Artist Vocabulary": vocabulary or AUTO_VOCAB,
                "Kromoss Artists": artists,
                "Kromoss Artist Strength": float(strength),
                "Kromoss Artist Mode": mode,
                "Kromoss Artist Bias": bias_mapping,
                "Kromoss Artist Length Comp": float(length_comp),
                "Kromoss Artist Ref Tokens": int(ref_tokens),
                "Kromoss Artist Unknown": unknown_artist,
            }
        )


def kromoss_artists_api(_demo, app):
    @app.get("/internal/kromoss_artists/search")
    async def search(file: str = "", vocab: str = AUTO_VOCAB, q: str = "", limit: int = 25):
        return search_payload(file, vocab, q, limit=limit)

    @app.get("/internal/kromoss_artists/info")
    async def info(file: str = "", vocab: str = AUTO_VOCAB):
        return info_payload(file, vocab)


on_app_started(kromoss_artists_api)
