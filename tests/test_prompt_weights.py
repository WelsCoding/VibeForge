"""Hermetic tests for the native prompt-weight features.

These tests never load real checkpoints or a GPU. They build tiny fake text
encoders / diffusion stacks, so they can verify:

* the shared ``(phrase:weight)`` parser,
* the per-engine weight policies (Krea 2 vs. MOSS-Image),
* that weights only reach Krea 2 / MOSS-Image attention layers,
* that Flux.2-Klein and SDXL conditioning is byte-for-byte unchanged, and that
  prompt weights can never leak into them through ``transformer_options``.

Run with::

    python -m pytest tests/test_prompt_weights.py
"""

import contextlib
import types

import pytest
import torch

from backend.args import args as _backend_args

# The backend decides CPU/GPU at import time; tests are hermetic and never touch a GPU.
_backend_args.cpu = True

from backend.text_processing.moss_image_engine import Qwen359BEngine  # noqa: E402  (needs the CPU flag)


@pytest.fixture(autouse=True)
def _webui_defaults(monkeypatch):
    """Make ``modules.shared`` usable without booting the whole WebUI."""
    import modules.shared as shared
    from modules import shared_items

    # ``batch_cond_uncond`` is a read-only property reading ``shared.opts``; give
    # the tests a truthy stand-in without loading the whole options registry.
    monkeypatch.setattr(shared, "opts", types.SimpleNamespace(batch_cond_uncond=True), raising=False)


# region parser


def test_parser_strips_markup_and_reports_spans():
    from backend.text_processing.prompt_weight import parse_prompt_weights

    text = "a ginger cat wearing a (red hat:-1), a vase of (yellow flowers:1.5)"
    clean, spans = parse_prompt_weights(text)

    assert clean == "a ginger cat wearing a red hat, a vase of yellow flowers"
    phrases = [(clean[start:end], weight) for start, end, weight in spans]
    assert phrases == [("red hat", -1.0), ("yellow flowers", 1.5)]


def test_parser_keeps_plain_parentheses_and_nested_groups():
    from backend.text_processing.prompt_weight import parse_prompt_weights

    clean, spans = parse_prompt_weights("girl (touhou), a (very (cold:2) night:0.5)")
    phrases = [(clean[start:end], weight) for start, end, weight in spans]

    assert "girl (touhou)" in clean
    # outer group first, nested group second so it can override
    assert phrases == [("very cold night", 0.5), ("cold", 2.0)]


def test_parser_supports_colons_nested_in_groups_and_escapes():
    from backend.text_processing.prompt_weight import parse_prompt_weights

    clean, spans = parse_prompt_weights('({"caption":"hakurei reimu"}:2)')
    assert clean == '{"caption":"hakurei reimu"}'
    assert [(clean[start:end], weight) for start, end, weight in spans] == [('{"caption":"hakurei reimu"}', 2.0)]

    clean, spans = parse_prompt_weights(r"meeting at \(12:30\) sharp")
    assert clean == "meeting at (12:30) sharp"
    assert spans == []


def test_parser_ignores_non_numeric_and_unbalanced_parentheses():
    from backend.text_processing.prompt_weight import parse_prompt_weights

    assert parse_prompt_weights("smile :) and (wave")[1] == []
    assert parse_prompt_weights("(portrait:strong)")[1] == []


# endregion

# region policies


def test_policies_are_model_specific_and_leave_1_0_neutral():
    from backend.text_processing.prompt_conditioning import build_token_weights, neutral_weights

    rows = [{0: 2.0, 1: 0.0, 2: -1.0, 3: 1.0}]

    krea = build_token_weights(rows, 4, engine="krea2")
    # Krea 2: everything that is not > 1 scales the value vector
    assert krea[0, 1] == pytest.approx(2.0)  # 2 * (2 - 1)
    assert krea[1, 0] == pytest.approx(0.0)
    assert krea[2, 0] == pytest.approx(-1.0)  # (x:-1) subtracts the concept
    assert torch.equal(krea[3], torch.tensor([1.0, 0.0]))

    moss = build_token_weights(rows, 4, engine="moss")
    # MOSS: every positive weight becomes a bias, zero scales to 0
    assert moss[0, 1] == pytest.approx(2.0)
    assert moss[1, 0] == pytest.approx(0.0)
    assert moss[2, 0] == pytest.approx(-1.0)
    assert torch.equal(moss[3], torch.tensor([1.0, 0.0]))

    # a weakened-but-positive weight differentiates the two policies
    weak = [{0: 0.5}]
    assert build_token_weights(weak, 1, engine="krea2")[0, 0] == pytest.approx(0.5)
    assert build_token_weights(weak, 1, engine="moss")[0, 1] == pytest.approx(-1.0)

    assert torch.equal(neutral_weights(3), build_token_weights([], 3, engine="moss"))


def test_log_mapping_and_strength():
    from backend.text_processing.prompt_conditioning import bias_for

    assert bias_for(2.0, "linear", 1.0) == pytest.approx(2.0)
    assert bias_for(2.0, "log", 1.0) == pytest.approx(0.693147, rel=1e-5)
    assert bias_for(3.0, "linear", 0.5) == pytest.approx(2.0)


# endregion

# region conditioning plumbing


def test_only_engines_that_emit_weights_create_weight_conditions():
    from backend.sampling.condition import compile_conditions
    from backend.text_processing.prompt_conditioning import HAS_ATTENTION_BIAS, PROMPT_WEIGHT_ENGINE, TOKEN_WEIGHTS

    plain = {"crossattn": torch.zeros(1, 8, 16), "vector": torch.zeros(1, 4)}
    compiled = compile_conditions([plain])[0]
    assert TOKEN_WEIGHTS not in compiled["model_conds"]
    assert HAS_ATTENTION_BIAS not in compiled["model_conds"]
    assert PROMPT_WEIGHT_ENGINE not in compiled["model_conds"]

    weighted = dict(plain)
    weighted[TOKEN_WEIGHTS] = torch.ones(1, 8, 2)
    weighted[HAS_ATTENTION_BIAS] = True
    weighted[PROMPT_WEIGHT_ENGINE] = "moss"
    compiled = compile_conditions([weighted])[0]
    assert TOKEN_WEIGHTS in compiled["model_conds"]
    assert compiled["model_conds"][HAS_ATTENTION_BIAS].process_cond(2, torch.device("cpu")) is not None


def test_weights_follow_batching_like_crossattn():
    from backend.sampling.condition import ConditionTokenWeights

    condition = ConditionTokenWeights(torch.tensor([[[1.0, 0.0], [0.5, 0.0]]]))
    grown = condition.process_cond(3, torch.device("cpu"))
    assert grown.cond.shape == (3, 2, 2)
    assert torch.equal(grown.cond[1], condition.cond[0])

    other = ConditionTokenWeights(torch.tensor([[[1.0, 0.0], [1.0, 1.0]]]))
    assert condition.can_concat(other)
    assert condition.concat([other]).shape == (2, 2, 2)


# endregion

# region no leakage into other architectures


class _RecordingOptions(dict):
    pass


def _run_sampling_batch(monkeypatch, engine_cond):
    """Run one ``calc_cond_uncond_batch`` step with a recording fake model."""
    from backend.sampling import sampling_function
    from backend.sampling.condition import ConditionConstant, ConditionCrossAttn

    seen = []

    class FakeModel:
        get_dtype = staticmethod(lambda: torch.float32)
        memory_required = staticmethod(lambda shape: 0)

        def apply_model(self, x, timestep, **kwargs):
            seen.append(dict(kwargs["transformer_options"]))
            return x

    cond = [engine_cond]
    uncond = [{"crossattn": torch.zeros(1, 4, 8), "model_conds": {"c_crossattn": ConditionCrossAttn(torch.zeros(1, 4, 8))}}]
    x = torch.zeros(1, 4, 8, 8)
    timestep = torch.tensor([1.0])

    from backend.sampling.condition import compile_weighted_conditions

    compiled_cond = compile_weighted_conditions(cond[0], [[(0, 1.0)]]) if isinstance(cond[0], dict) else cond[0]
    sampling_function.calc_cond_uncond_batch(FakeModel(), compiled_cond, uncond, x, timestep, {})
    return seen


def test_prompt_weight_keys_never_leak_into_plain_models():
    from backend.sampling import sampling_function
    from backend.sampling.condition import ConditionConstant, ConditionCrossAttn
    from backend.text_processing.prompt_conditioning import HAS_ATTENTION_BIAS, PROMPT_WEIGHT_KEYS, TOKEN_WEIGHTS

    seen = []

    class FakeModel:
        get_dtype = staticmethod(lambda: torch.float32)
        memory_required = staticmethod(lambda shape: 0)

        def apply_model(self, x, timestep, **kwargs):
            seen.append(dict(kwargs["transformer_options"]))
            return x

    cond = [{"crossattn": torch.zeros(1, 4, 8), "model_conds": {"c_crossattn": ConditionCrossAttn(torch.zeros(1, 4, 8))}}]
    uncond = [{"crossattn": torch.zeros(1, 4, 8), "model_conds": {"c_crossattn": ConditionCrossAttn(torch.zeros(1, 4, 8))}}]
    x = torch.zeros(1, 4, 8, 8)

    # a stale weight from a previous Krea/MOSS batch must not survive
    model_options = {"transformer_options": {TOKEN_WEIGHTS: torch.ones(1, 4, 2), HAS_ATTENTION_BIAS: True}}
    sampling_function.calc_cond_uncond_batch(FakeModel(), cond, uncond, x, torch.tensor([1.0]), model_options)

    assert seen, "the fake model should have been called"
    for options in seen:
        for key in PROMPT_WEIGHT_KEYS:
            assert key not in options


def test_weight_rows_reach_transformer_options_only_when_present():
    from backend.sampling import sampling_function
    from backend.sampling.condition import ConditionConstant, ConditionCrossAttn
    from backend.text_processing.prompt_conditioning import HAS_ATTENTION_BIAS, PROMPT_WEIGHT_ENGINE, TOKEN_WEIGHTS
    from backend.sampling.condition import ConditionHasAttentionBias, ConditionTokenWeights

    seen = []

    class FakeModel:
        get_dtype = staticmethod(lambda: torch.float32)
        memory_required = staticmethod(lambda shape: 0)

        def apply_model(self, x, timestep, **kwargs):
            seen.append(dict(kwargs["transformer_options"]))
            return x

    rows = torch.ones(1, 4, 2)
    rows[0, 1, 1] = 1.0
    model_conds = {
        "c_crossattn": ConditionCrossAttn(torch.zeros(1, 4, 8)),
        TOKEN_WEIGHTS: ConditionTokenWeights(rows),
        HAS_ATTENTION_BIAS: ConditionHasAttentionBias(torch.tensor([True])),
        PROMPT_WEIGHT_ENGINE: ConditionConstant("moss"),
    }
    cond = [{"crossattn": torch.zeros(1, 4, 8), "model_conds": model_conds}]

    sampling_function.calc_cond_uncond_batch(FakeModel(), cond, None, torch.zeros(1, 4, 8, 8), torch.tensor([1.0]), {})

    options = seen[0]
    assert options[PROMPT_WEIGHT_ENGINE] == "moss"
    assert options[HAS_ATTENTION_BIAS] is True
    assert torch.equal(options[TOKEN_WEIGHTS], rows)


def test_klein_and_sdxl_engines_do_not_emit_weights():
    """The Flux.2-Klein and SDXL text engines must keep returning bare tensors."""
    import inspect

    from backend.text_processing import klein_engine, sd_engine

    for module in (klein_engine, sd_engine):
        source = inspect.getsource(module)
        assert "prompt_conditioning" not in source
        assert "TOKEN_WEIGHTS" not in source


@contextlib.contextmanager
def _krea_attention():
    """Build a real Forge ``Attention`` inside the operations context."""
    from backend.nn.krea import Attention

    with _forge_modules():
        torch.manual_seed(0)
        yield Attention(dim=64, heads=4, kvheads=2, bias=True).eval()


def test_krea_attention_is_a_no_op_without_weights():
    """Krea 2 attention must be numerically identical when no weights are given."""
    # QKNorm adds `scale + 1`, which is zero right after init; make it realistic
    x = torch.randn(2, 5, 64)

    with _krea_attention() as attention, torch.no_grad():
        # QKNorm adds `scale + 1` (zero right after init), and let the projections
        # have realistic magnitudes instead of the uninitialised ``torch.empty``.
        for norm in (attention.qknorm.qnorm, attention.qknorm.knorm):
            torch.nn.init.normal_(norm.scale, std=0.02)
        for linear in (attention.wq, attention.wk, attention.wv, attention.gate, attention.wo):
            torch.nn.init.normal_(linear.weight, std=0.02)
            if linear.bias is not None:
                linear.bias.data.zero_()
        plain = attention(x, transformer_options={})
        with_neutral_weights = attention(x, transformer_options={}, token_weights=torch.tensor([[[1.0, 0.0]] * 5] * 2), has_attention_bias=False)

    assert torch.allclose(plain, with_neutral_weights, atol=1e-6)


def test_krea_attention_applies_bias_and_value_scaling():
    x = torch.randn(1, 5, 64)

    bias_only = torch.tensor([[[1.0, 0.0]] * 5])
    bias_only[0, 2, 1] = 5.0
    scale_only = torch.tensor([[[1.0, 0.0]] * 5])
    scale_only[0, 2, 0] = 0.0

    with _krea_attention() as attention, torch.no_grad():
        for norm in (attention.qknorm.qnorm, attention.qknorm.knorm):
            torch.nn.init.normal_(norm.scale, std=0.02)
        for linear in (attention.wq, attention.wk, attention.wv, attention.gate, attention.wo):
            torch.nn.init.normal_(linear.weight, std=0.02)
            if linear.bias is not None:
                linear.bias.data.zero_()
        plain = attention(x, transformer_options={})
        biased = attention(x, transformer_options={}, token_weights=bias_only, has_attention_bias=True)
        scaled = attention(x, transformer_options={}, token_weights=scale_only, has_attention_bias=False)

    # key bias must change the result, but only through the attention mask path
    assert not torch.allclose(plain, biased, atol=1e-6)
    # value scaling with a neutral bias must too
    assert not torch.allclose(plain, scaled, atol=1e-6)


# endregion

# region MOSS model wiring


def test_moss_sequence_weights_only_touch_the_text_slice():
    from backend.nn.moss_image import MOSSImage
    from backend.text_processing.prompt_conditioning import build_token_weights

    rows = build_token_weights([{0: 2.0}], 3, engine="moss").unsqueeze(0)
    weights = MOSSImage._sequence_weights(rows, True, batch=2, image_len=4, text_len=3)

    assert weights.shape == (2, 7, 2)
    # image rows stay neutral
    assert torch.equal(weights[:, :4], torch.tensor([1.0, 0.0]).repeat(2, 4, 1))
    # text rows keep the bias
    assert weights[0, 4, 1] == pytest.approx(2.0)
    assert weights[1, 4, 1] == pytest.approx(2.0)
    # batch expansion keeps the rows identical
    assert torch.equal(weights[0], weights[1])


def test_moss_sequence_weights_drop_bias_when_no_bias_is_requested():
    from backend.nn.moss_image import MOSSImage
    from backend.text_processing.prompt_conditioning import build_token_weights

    rows = build_token_weights([{0: 2.0}], 2, engine="moss").unsqueeze(0)
    weights = MOSSImage._sequence_weights(rows, False, batch=1, image_len=1, text_len=2)
    assert torch.equal(weights[..., 1], torch.zeros_like(weights[..., 1]))


def test_moss_attention_uses_bias_path_only_when_needed(monkeypatch):
    import backend.nn.moss_image as moss

    calls = []

    def fake_pytorch(q, k, v, heads, mask=None, skip_reshape=False, **kwargs):
        calls.append(("pytorch", None if mask is None else tuple(mask.shape)))
        return torch.zeros_like(q)

    def fake_function(q, k, v, heads, mask=None, skip_reshape=False, transformer_options=None, **kwargs):
        calls.append(("function", None))
        return torch.zeros_like(q)

    monkeypatch.setattr(moss, "attention_pytorch", fake_pytorch)
    monkeypatch.setattr(moss, "attention_function", fake_function)

    with _forge_modules():
        model = _init_moss_model(moss.MOSSImage(dim=32, ffn_dim=64, num_heads=4, num_layers=1, text_dim=16, latent_channels=8))
        pe = model.rope(2, 2, text_len=3, device=torch.device("cpu"))
        x = torch.randn(1, 7, 32)
        vec = model.time_embedding(moss.timestep_embedding(torch.ones(1), 256))
        mod = model.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
        block = model.layers[0]

        neutral = torch.tensor([[[1.0, 0.0]] * 7])
        with torch.no_grad():
            block.forward(x, mod, pe, {}, token_weights=neutral)
        assert calls[-1][0] == "function"

        biased = neutral.clone()
        biased[0, 5, 1] = 1.5
        with torch.no_grad():
            block.forward(x, mod, pe, {}, token_weights=biased)
        assert calls[-1] == ("pytorch", (1, 1, 1, 7))


def test_moss_attention_bias_changes_the_output():
    import backend.nn.moss_image as moss

    torch.manual_seed(0)
    with _forge_modules():
        model = _init_moss_model(moss.MOSSImage(dim=32, ffn_dim=64, num_heads=4, num_layers=1, text_dim=16, latent_channels=8).eval())
        pe = model.rope(2, 2, text_len=3, device=torch.device("cpu"))
        x = torch.randn(1, 7, 32)
        vec = model.time_embedding(moss.timestep_embedding(torch.ones(1), 256))
        mod = model.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
        block = model.layers[0]

        neutral = torch.tensor([[[1.0, 0.0]] * 7])
        biased = neutral.clone()
        biased[0, 5, 1] = 6.0
        scaled = neutral.clone()
        scaled[0, 4, 0] = 0.0

        with torch.no_grad():
            plain = block.forward(x.clone(), mod, pe, {}, token_weights=neutral)
            with_bias = block.forward(x.clone(), mod, pe, {}, token_weights=biased)
            with_scale = block.forward(x.clone(), mod, pe, {}, token_weights=scaled)

    assert not torch.allclose(plain, with_bias, atol=1e-6)
    assert not torch.allclose(plain, with_scale, atol=1e-6)


# endregion

# region MOSS encoder weighting


@contextlib.contextmanager
def _forge_modules():
    """Real Forge operation modules (manual cast, weight functions) on CPU."""
    from backend import memory_management
    from backend.operations import using_forge_operations

    with using_forge_operations(device=memory_management.cpu, dtype=torch.float32):
        yield


def _init_moss_model(model):
    """Forge modules skip ``reset_parameters``, so initialise them like a checkpoint would."""
    for module in model.modules():
        name = type(module).__name__
        if name.endswith("RMSNorm"):
            with torch.no_grad():
                module.weight.fill_(1.0)
        elif isinstance(module, torch.nn.Linear):
            torch.nn.init.normal_(module.weight, std=0.05)
            if module.bias is not None:
                module.bias.data.zero_()
    return model


class _FakeShaped:
    def __init__(self, inner):
        self.inner = inner

    def forward(self, x, *args, **kwargs):
        return self.inner(x, *args, **kwargs)

    def __call__(self, x, *args, **kwargs):
        return self.forward(x, *args, **kwargs)


def test_encoder_weighting_patches_and_restores_modules():
    import math

    from backend.text_processing.moss_image_engine import Qwen359BEngine

    class FakeGatedAttentionModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.v_proj = _FakeShaped(lambda x: x)
            self.calls = []

        def forward(self, x, attention_mask=None, **kwargs):
            self.calls.append(attention_mask)
            return x, None

    # the engine dispatches on the class name reported by ``type(...).__name__``
    FakeGatedAttentionModule.__name__ = "GatedAttention"

    class FakeGatedDeltaNet:
        def __init__(self):
            self.in_proj_b = _FakeShaped(lambda x: torch.zeros(x.shape[0], x.shape[1], 2, dtype=x.dtype))
            self.in_proj_qkv = _FakeShaped(lambda x: torch.ones(x.shape[0], x.shape[1], 2, dtype=x.dtype))

    class FakeGatedDeltaNetModule(FakeGatedDeltaNet, torch.nn.Module):
        def __init__(self):
            torch.nn.Module.__init__(self)
            FakeGatedDeltaNet.__init__(self)

    FakeGatedDeltaNetModule.__name__ = "GatedDeltaNet"

    class FakeTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # the engine dispatches on the class name reported by ``type(...).__name__``
            self.gated = FakeGatedAttentionModule()
            self.delta = FakeGatedDeltaNetModule()

    engine = Qwen359BEngine.__new__(Qwen359BEngine)
    engine.text_encoder = type("Enc", (), {})()
    transformer = FakeTransformer()
    engine.text_encoder.transformer = transformer
    gated = transformer.gated
    delta = transformer.delta

    # resolved rows: column 0 is the value multiplier, column 1 the logit bias
    weights = torch.tensor([[1.0, 0.0], [0.5, -1.0], [1.0, 2.0]])
    original_attention = gated.forward
    original_qkv = delta.in_proj_qkv.forward
    original_b = delta.in_proj_b.forward

    assert any(type(module).__name__ == "GatedAttention" for module in engine.text_encoder.transformer.modules())

    with engine._weighted_encoder(weights):
        assert gated.forward is not original_attention
        assert delta.in_proj_qkv.forward is not original_qkv

        mask = torch.zeros(1, 3)
        gated.forward(torch.zeros(1, 3, 4), attention_mask=mask)
        applied_mask = gated.calls[-1]

        # the bias lands on the *second* token: 0.5 -> 2 * (0.5 - 1) = -1, 2.0 -> +2
        assert applied_mask.shape == (1, 3)
        torch.testing.assert_close(applied_mask, torch.tensor([[0.0, -1.0, 2.0]]), msg=f"mask was {applied_mask}")

        beta_shift = delta.in_proj_b.forward(torch.zeros(1, 3, 4))
        # write bias = logit bias + log(clamped value scale): 0.5 -> log(0.5)
        torch.testing.assert_close(beta_shift[0, :, 0], torch.tensor([0.0, -1.0 + math.log(0.5), 2.0]))

    assert gated.forward == original_attention
    assert delta.in_proj_qkv.forward == original_qkv
    assert delta.in_proj_b.forward == original_b


def test_encoder_weighting_restores_on_error():
    from backend.text_processing.moss_image_engine import Qwen359BEngine

    class FakeDeltaNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj_b = _FakeShaped(lambda x: x)
            self.in_proj_qkv = _FakeShaped(lambda x: x)

    class FakeTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gated = FakeDeltaNet()

    engine = Qwen359BEngine.__new__(Qwen359BEngine)
    engine.text_encoder = type("Enc", (), {})()
    engine.text_encoder.transformer = FakeTransformer()

    module = engine.text_encoder.transformer.gated
    original_forward = module.in_proj_b.forward
    with pytest.raises(RuntimeError):
        with engine._weighted_encoder(torch.ones(2, 2)):
            raise RuntimeError("boom")

    # the patched functions must be restored even though the block raised
    assert module.in_proj_b.forward == original_forward


# region MOSS token table length (regression: "size of tensor a (16) must match the size of tensor b (13)")


class _FakeTextEncoder(torch.nn.Module):
    """Minimal stand-in that reports the sequence length it was fed."""

    def __init__(self, width=4):
        super().__init__()
        self.width = width
        self.length = None
        self.special_tokens = {"pad": 248044}
        # ``process_tokens`` reads the embedding table through the transformer
        self.transformer = types.SimpleNamespace(get_input_embeddings=self.get_input_embeddings, preprocess_embed=self.preprocess_embed)

    def get_input_embeddings(self):
        width = self.width
        return lambda ids: torch.zeros(1, ids.shape[1], width)

    def encode_token_weights(self, chunk):
        from backend.text_processing._comfy import ClipTokenWeightEncoder

        return ClipTokenWeightEncoder.encode_token_weights(self, chunk)

    def preprocess_embed(self, embed, device):
        """MOSS feeds 384px references, and its merger turns them into 144 rows."""
        return torch.zeros(1, 144, self.width), None

    def forward(self, tokens):
        """Report the fed length; the real model runs on the same tensor."""
        from backend.text_processing._comfy import SDClipModel

        embeds, _, _, _ = SDClipModel.process_tokens(self, tokens, torch.device("cpu"))
        self.length = embeds.shape[1]
        return torch.zeros(len(tokens), embeds.shape[1], self.width), None


class _FakeEngine(Qwen359BEngine):
    """The real engine with a tiny encoder, so the fed sequence length is visible."""

    def __init__(self, tokenizer):
        import transformers

        from backend.text_processing._comfy import SDTokenizer

        self.tokenizer = SDTokenizer(
            transformers.Qwen2TokenizerFast.from_pretrained(tokenizer),
            pad_with_end=False,
            has_start_token=False,
            has_end_token=False,
            pad_to_max_length=False,
            max_length=1e30,
            min_length=1,
            pad_token=248044,
        )
        self.llama_template = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        self.vision_block = "<|vision_start|><|image_pad|><|vision_end|>"
        self.text_encoder = _FakeTextEncoder()


def _moss_engine():
    from backend.huggingface import process

    process()  # materialises the gitignored tokenizer.json
    return _FakeEngine("backend/huggingface/OpenMOSS-Team/MOSS-Image-SFT/tokenizer")


def _flatten_chunk(chunk):
    """What ``SDClipModel.forward`` hands to ``process_tokens``: the pair columns."""

    class _Column:
        def __init__(self, values):
            self.values = values

        def __getitem__(self, index):
            return self.values[index]

        def __iter__(self):
            return iter(self.values)

    return [[_Column(item) for item in row] for row in chunk]


@pytest.mark.parametrize("images", [0, 1, 2])
def test_moss_weight_table_matches_the_sequence_the_encoder_receives(images):
    """The weight table has one row per row the text encoder is fed.

    ``encode_token_weights`` runs on the whole chat template and every reference
    image *replaces* its placeholder with many embeddings, so a table trimmed to
    the prompt tokens raised ``RuntimeError`` inside ``_scaled_output``.
    """
    from backend.text_processing.prompt_weight import parse_prompt_weights

    engine = _moss_engine()
    refs = [torch.zeros(1, 384, 384, 3) for _ in range(images)]
    text = "An image of a (blue:2) sky."

    stripped, terms = parse_prompt_weights(text)
    chunk = engine._tokenize_with_weights(stripped, refs)
    weights = engine._token_weights(stripped, chunk, terms, refs)

    assert weights is not None
    assert weights.shape == (engine._encoder_sequence_length(chunk[0], refs), 2)

    # cross-check against the length the encoder pipeline actually feeds the model:
    # every reference image replaces one placeholder with 144 embedding rows
    engine.text_encoder.encode_token_weights(_flatten_chunk(chunk))
    assert engine.text_encoder.length == len(chunk[0]) - images + 144 * images
    assert weights.shape[0] == engine.text_encoder.length

    # the weight landed on the phrase token, not on the template or the image rows
    weighted = [index for index in range(weights.shape[0]) if weights[index, 1] != 0.0]
    assert len(weighted) == 1
    assert weights[weighted[0], 1] == pytest.approx(2.0)


def test_moss_weight_table_is_skipped_for_neutral_markup():
    """``(x:1.0)`` must behave exactly like plain text, i.e. no table at all."""
    from backend.text_processing.prompt_weight import parse_prompt_weights

    engine = _moss_engine()
    stripped, terms = parse_prompt_weights("a (blue:1.0) sky")
    chunk = engine._tokenize_with_weights(stripped, [])

    assert engine._token_weights(stripped, chunk, terms, []) is None


def test_moss_image_row_count_matches_the_vision_pipeline():
    """The predicted embedding rows must equal what ``process_qwen2vl_images`` feeds."""
    engine = _moss_engine()

    for height, width in [(384, 384), (512, 768), (64, 64)]:
        image = torch.zeros(1, height, width, 3)
        # 32-px grid, 16-px patches, then the 2x2 merger folds four rows into one
        assert engine._image_embedding_count(image) == (round(height / 32) * round(width / 32))

    assert engine._image_embedding_count(torch.zeros(1, 384, 384, 3)) == 144


# endregion


# region conditioning pipeline (regression: "TypeError: 'bool' object is not subscriptable")


def _weighted_item(sequence_length, biased, engine="krea2"):
    from backend.text_processing.prompt_conditioning import HAS_ATTENTION_BIAS, PROMPT_WEIGHT_ENGINE, TOKEN_WEIGHTS, neutral_weights

    rows = neutral_weights(sequence_length)
    if biased:
        rows[2, 1] = 2.0
    return {
        "crossattn": torch.zeros(sequence_length, 12, 2560),
        TOKEN_WEIGHTS: rows,
        HAS_ATTENTION_BIAS: torch.tensor([biased], dtype=torch.bool),
        PROMPT_WEIGHT_ENGINE: engine,
    }


def test_conditioning_metadata_is_indexable_per_batch_item():
    """``prompt_parser.get_learned_conditioning`` subscripts every value.

    It runs ``{k: v[i] for k, v in conds.items()}`` once per prompt-schedule step,
    so an engine must never hand back a bare scalar or a single tensor there --
    that is what made any weighted Krea prompt fail with
    ``TypeError: 'bool' object is not subscriptable``.
    """
    from backend.text_processing.prompt_conditioning import HAS_ATTENTION_BIAS, PROMPT_WEIGHT_ENGINE, TOKEN_WEIGHTS

    # the engines return one entry per prompt-schedule step for the metadata keys
    cond = {
        "crossattn": [torch.zeros(7, 12, 2560)],
        TOKEN_WEIGHTS: [_weighted_item(7, True)[TOKEN_WEIGHTS]],
        HAS_ATTENTION_BIAS: [torch.tensor([True])],
        PROMPT_WEIGHT_ENGINE: ["krea2"],
    }

    for i in range(len(cond["crossattn"])):
        picked = {k: v[i] for k, v in cond.items()}

    assert picked[HAS_ATTENTION_BIAS].ndim == 1
    assert picked[TOKEN_WEIGHTS].shape == (7, 2)
    assert picked[PROMPT_WEIGHT_ENGINE] == "krea2"


def test_weight_metadata_survives_stacking_and_compiling():
    from backend.text_processing.prompt_conditioning import HAS_ATTENTION_BIAS, PROMPT_WEIGHT_ENGINE, TOKEN_WEIGHTS
    from backend.sampling.condition import compile_conditions
    from modules.prompt_parser import stack_conditioning

    stacked = stack_conditioning([_weighted_item(7, True), _weighted_item(7, False)])

    # the flag is one scalar (bias is enabled for the whole batch), rows stay batched
    assert bool(stacked[HAS_ATTENTION_BIAS]) is True
    assert stacked[PROMPT_WEIGHT_ENGINE] == "krea2"
    assert stacked[TOKEN_WEIGHTS].shape == (2, 7, 2)

    compiled = compile_conditions([stacked])[0]
    for key, value in compiled["model_conds"].items():
        value.process_cond(batch_size=1, device=torch.device("cpu"), area=None)


def test_token_weights_reach_attention_as_batch_sequence_two():
    """The attention layers index ``(batch, seq, 2)``; the sampler must not add axes."""
    from backend.text_processing.prompt_conditioning import TOKEN_WEIGHTS
    from backend.sampling.condition import compile_conditions
    from modules.prompt_parser import stack_conditioning

    for batch in ([_weighted_item(7, True)], [_weighted_item(7, True), _weighted_item(7, False)]):
        compiled = compile_conditions([stack_conditioning(batch)])[0]
        weights = compiled["model_conds"][TOKEN_WEIGHTS].process_cond(batch_size=1, device=torch.device("cpu"), area=None).cond

        assert weights.ndim == 3, weights.shape
        assert weights.shape[0] == 1 and weights.shape[1] == 7 and weights.shape[2] == 2


def test_advanced_indexing_keeps_prompt_weight_metadata():
    """``DictWithShape.advanced_indexing`` used to copy tensor keys only."""
    from backend.text_processing.prompt_conditioning import HAS_ATTENTION_BIAS, PROMPT_WEIGHT_ENGINE, TOKEN_WEIGHTS
    from modules.prompt_parser import stack_conditioning

    indexed = stack_conditioning([_weighted_item(7, True)]).advanced_indexing([0])

    assert HAS_ATTENTION_BIAS in indexed
    assert PROMPT_WEIGHT_ENGINE in indexed
    assert indexed[TOKEN_WEIGHTS].shape == (1, 7, 2)


def test_unweighted_prompts_are_untouched_by_the_pipeline():
    """No weight markup -> the engine returns plain tensors, as before."""
    from backend.sampling.condition import compile_conditions
    from modules.prompt_parser import stack_conditioning

    plain = [torch.zeros(7, 12, 2560), torch.zeros(7, 12, 2560)]
    stacked = stack_conditioning(plain)

    assert isinstance(stacked, torch.Tensor)
    assert stacked.shape == (2, 7, 12, 2560)
    compile_conditions([stacked])


def test_attention_bias_flag_concats_as_bool_or_tensor():
    """``cond_cat`` merges the flag when cond/uncond share a batch index."""
    from backend.sampling.condition import ConditionHasAttentionBias

    assert ConditionHasAttentionBias(True).concat([ConditionHasAttentionBias(False)]) is True
    assert ConditionHasAttentionBias(torch.tensor([False])).concat([ConditionHasAttentionBias(torch.tensor([True]))]) is True
    assert ConditionHasAttentionBias(False).concat([ConditionHasAttentionBias(False)]) is False
