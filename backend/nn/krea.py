# https://github.com/Comfy-Org/ComfyUI/blob/v0.26.1/comfy/ldm/krea2/model.py
# https://github.com/lbouaraba/comfyui-krea2edit/blob/main/__init__.py

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from backend.args import dynamic_args
from backend.attention import attention_function, attention_pytorch
from backend.memory_management import cast_to
from backend.misc.image_resize import adaptive_resize
from backend.nn.flux import EmbedND, timestep_embedding
from backend.operations import repeat_kv_for_gqa
from backend.quant_ops import ck
from backend.text_processing.prompt_conditioning import HAS_ATTENTION_BIAS, TOKEN_WEIGHTS
from backend.utils import pad_to_patch_size


def _imgids(bs: int, frame: int, h_: int, w_: int, device: torch.device) -> torch.Tensor:
    ids = torch.zeros(h_, w_, 3, device=device, dtype=torch.float32)
    ids[..., 0] = frame
    ids[..., 1] = torch.arange(h_, device=device, dtype=torch.float32)[:, None]
    ids[..., 2] = torch.arange(w_, device=device, dtype=torch.float32)[None, :]
    return ids.reshape(1, h_ * w_, 3).repeat(bs, 1, 1)


class RMSNorm(nn.Module):
    def __init__(self, features: int, eps: float = 1e-5):
        super().__init__()

        self.eps = eps
        self.scale = nn.Parameter(torch.empty(features))

    def fp32_weight(self, x):
        return cast_to(self.scale, dtype=torch.float32, device=x.device) + 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), weight=self.fp32_weight(x).to(x.dtype), eps=self.eps)

    def modulated(self, x, scale, shift):
        if torch.is_grad_enabled():
            return torch.addcmul(shift, 1 + scale, self(x))
        # Fold the learned RMSNorm weight into the AdaLN scale before rounding.
        scale = (self.fp32_weight(x) * (1 + scale.float()) - 1).to(x.dtype)
        return ck.rms_adaln(x, scale, shift, self.eps)


class QKNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()

        self.qnorm = RMSNorm(dim)
        self.knorm = RMSNorm(dim)

    def forward(self, q, k):
        return self.qnorm(q), self.knorm(k)


class SwiGLU(nn.Module):
    def __init__(self, features: int, multiplier: int, bias: bool = False, multiple: int = 128):
        super().__init__()

        mlpdim = int(2 * features / 3) * multiplier
        mlpdim = multiple * ((mlpdim + multiple - 1) // multiple)
        self.gate = nn.Linear(features, mlpdim, bias=bias)
        self.up = nn.Linear(features, mlpdim, bias=bias)
        self.down = nn.Linear(mlpdim, features, bias=bias)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)).mul_(self.up(x)))


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, kvheads: Optional[int] = None, bias: bool = False):
        super().__init__()

        self.heads = heads
        self.kvheads = kvheads if kvheads is not None else heads
        self.headdim = dim // self.heads
        self.wq = nn.Linear(dim, self.headdim * self.heads, bias=bias)
        self.wk = nn.Linear(dim, self.headdim * self.kvheads, bias=bias)
        self.wv = nn.Linear(dim, self.headdim * self.kvheads, bias=bias)
        self.gate = nn.Linear(dim, dim, bias=bias)
        self.qknorm = QKNorm(self.headdim)
        self.wo = nn.Linear(dim, dim, bias=bias)

    def forward(self, x, freqs=None, mask=None, transformer_options={}, token_weights=None, has_attention_bias=False):
        q, k, v, gate = self.wq(x), self.wk(x), self.wv(x), self.gate(x)
        q = q.unflatten(-1, (self.heads, self.headdim))
        k = k.unflatten(-1, (self.kvheads, self.headdim))
        v = v.unflatten(-1, (self.kvheads, self.headdim))

        attention_mask = mask
        if token_weights is not None:
            # Krea weights below 1 scale token values; weights above 1 add a key-logit bias.
            # ``v`` is still (B, L, kvheads, headdim) here; the prompt weights are
            # per *token*, so they are broadcast over heads and channels.
            if token_weights.ndim != 3 or token_weights.shape[0] != v.shape[0] or token_weights.shape[1] != v.shape[1] or token_weights.shape[2] != 2:
                raise ValueError(f"Krea 2 token weights have shape {tuple(token_weights.shape)}, expected ({v.shape[0]}, {v.shape[1]}, 2)")

            token_weights = token_weights.to(device=v.device)
            # (B, L) -> (B, L, 1, 1) so that it broadcasts over heads and channels
            value_scale = token_weights[..., 0].to(dtype=v.dtype)[:, :, None, None]
            v = v * value_scale

        if freqs is not None and not torch.is_grad_enabled():
            qnorm, knorm = self.qknorm.qnorm, self.qknorm.knorm
            q, k = ck.rms_rope_(q, k, freqs.transpose(1, 2), qnorm.fp32_weight(q), knorm.fp32_weight(k), qnorm.eps)
            q, k = q.transpose(1, 2), k.transpose(1, 2)
        else:
            q, k = self.qknorm(q.transpose(1, 2), k.transpose(1, 2))
            if freqs is not None:
                q, k = ck.apply_rope(q, k, freqs)
        k, v = repeat_kv_for_gqa(k, v.transpose(1, 2), self.heads, 1)

        if token_weights is not None and has_attention_bias:
            token_bias = token_weights[..., 1].to(device=q.device, dtype=q.dtype)[:, None, None, :]
            if attention_mask is not None:
                if attention_mask.ndim == 2:
                    if attention_mask.shape == (q.shape[0], k.shape[2]):
                        attention_mask = attention_mask[:, None, None, :]
                    else:
                        attention_mask = attention_mask[None, None, :, :]
                elif attention_mask.ndim == 3:
                    attention_mask = attention_mask[:, None, :, :]

                if attention_mask.dtype == torch.bool:
                    token_bias = token_bias.masked_fill(~attention_mask, torch.finfo(q.dtype).min)
                else:
                    token_bias = token_bias + attention_mask.to(dtype=token_bias.dtype)

            # The key bias is additive before softmax, so use SDPA directly rather than a
            # backend that may not support a per-token additive mask.
            out = attention_pytorch(q, k, v, self.heads, mask=token_bias, skip_reshape=True)
        else:
            out = attention_function(q, k, v, self.heads, mask=attention_mask, skip_reshape=True, transformer_options=transformer_options)
        return self.wo(out * F.sigmoid(gate))


class SimpleModulation(nn.Module):
    def __init__(self, dim: int):
        super().__init__()

        self.lin = nn.Parameter(torch.empty(2, dim))

    def forward(self, vec):
        out = vec + cast_to(self.lin, dtype=vec.dtype, device=vec.device).unsqueeze(0)
        scale, shift = out.chunk(2, dim=1)
        return scale, shift


class DoubleSharedModulation(nn.Module):
    def __init__(self, dim: int):
        super().__init__()

        self.lin = nn.Parameter(torch.empty(6 * dim))

    def forward(self, vec):
        out = vec + cast_to(self.lin, dtype=vec.dtype, device=vec.device)
        return out.chunk(6, dim=-1)


class TextFusionBlock(nn.Module):
    def __init__(self, features, heads, multiplier, bias=False, kvheads=None):
        super().__init__()

        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(features, heads, kvheads=kvheads, bias=bias)
        self.mlp = SwiGLU(features, multiplier, bias)

    def forward(self, x, mask=None, transformer_options={}):
        x.add_(self.attn(self.prenorm(x), mask=mask, transformer_options=transformer_options))
        x.add_(self.mlp(self.postnorm(x)))
        return x


class TextFusionTransformer(nn.Module):
    def __init__(self, num_txt_layers, txt_dim, heads, multiplier, bias=False, kvheads=None):
        super().__init__()

        self.layerwise_blocks = nn.ModuleList([TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads) for _ in range(2)])
        self.projector = nn.Linear(num_txt_layers, 1, bias=False)
        self.refiner_blocks = nn.ModuleList([TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads) for _ in range(2)])

    def forward(self, x, mask=None, transformer_options={}):
        b, l, n, d = x.shape
        x = x.reshape(b * l, n, d)
        for block in self.layerwise_blocks:
            x = block(x.contiguous(), mask=None, transformer_options=transformer_options)
        x = self.projector(x.unflatten(0, (b, l)).transpose(2, 3)).squeeze(-1)
        for block in self.refiner_blocks:
            x = block(x, mask=mask, transformer_options=transformer_options)
        return x


class SingleStreamBlock(nn.Module):
    def __init__(self, features, heads, multiplier, bias=False, kvheads=None):
        super().__init__()

        self.mod = DoubleSharedModulation(features)
        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(features, heads, kvheads=kvheads, bias=bias)
        self.mlp = SwiGLU(features, multiplier, bias)

    def forward(self, x, vec, freqs, mask=None, transformer_options={}, token_weights=None, has_attention_bias=False):
        prescale, preshift, pregate, postscale, postshift, postgate = self.mod(vec)
        x.addcmul_(
            pregate,
            self.attn(
                self.prenorm.modulated(x, prescale, preshift),
                freqs,
                mask,
                transformer_options=transformer_options,
                token_weights=token_weights,
                has_attention_bias=has_attention_bias,
            ),
        )
        x.addcmul_(postgate, self.mlp(self.postnorm.modulated(x, postscale, postshift)))
        return x


class LastLayer(nn.Module):
    def __init__(self, features, patch, channels):
        super().__init__()

        self.norm = RMSNorm(features)
        self.linear = nn.Linear(features, patch * patch * channels, bias=True)
        self.modulation = SimpleModulation(features)

    def forward(self, x, tvec):
        scale, shift = self.modulation(tvec)
        return self.linear(self.norm.modulated(x, scale, shift))


class SingleStreamDiT(nn.Module):
    def __init__(
        self,
        features=6144,
        tdim=256,
        txtdim=2560,
        heads=48,
        kvheads=12,
        multiplier=4,
        layers=28,
        patch=2,
        channels=16,
        bias=False,
        theta=1e3,
        txtlayers=12,
        txtheads=20,
        txtkvheads=20,
        **kwargs,
    ):
        super().__init__()

        self.patch = patch
        self.channels = channels
        self.tdim = tdim
        self.heads = heads
        self.txtdim = txtdim
        self.txtlayers = txtlayers

        headdim = features // heads
        axes = [headdim - 12 * (headdim // 16), 6 * (headdim // 16), 6 * (headdim // 16)]
        assert sum(axes) == headdim, f"axes {axes} sum != headdim {headdim}"
        self.pe_embedder = EmbedND(dim=headdim, theta=int(theta), axes_dim=axes)

        self.first = nn.Linear(channels * patch**2, features, bias=True)
        self.blocks = nn.ModuleList([SingleStreamBlock(features, heads, multiplier, bias, kvheads) for _ in range(layers)])
        self.tmlp = nn.Sequential(
            nn.Linear(tdim, features),
            nn.GELU(approximate="tanh"),
            nn.Linear(features, features),
        )
        self.txtfusion = TextFusionTransformer(txtlayers, txtdim, txtheads, multiplier, bias, txtkvheads)
        self.txtmlp = nn.Sequential(
            RMSNorm(txtdim),
            nn.Linear(txtdim, features),
            nn.GELU(approximate="tanh"),
            nn.Linear(features, features),
        )
        self.last = LastLayer(features, patch, channels)
        self.tproj = nn.Sequential(
            nn.GELU(approximate="tanh"),
            nn.Linear(features, features * 6),
        )

    def forward(self, x, timesteps, context, attention_mask=None, transformer_options={}, **kwargs):
        x = x.squeeze(2)
        bs, c, H_orig, W_orig = x.shape
        patch = self.patch

        x = pad_to_patch_size(x, (patch, patch))
        H, W = x.shape[-2], x.shape[-1]
        h_, w_ = H // patch, W // patch

        ref_latents: list[torch.Tensor] = dynamic_args.ref_latents

        if (_edit := bool(ref_latents)) is True:
            refs = []
            ref_grids = []
            for ref in ref_latents:
                if x.shape[0] == 2:  # batch_cond_uncond
                    ref = torch.cat((ref, ref), dim=0)
                if ref.shape != x.shape:
                    ref = adaptive_resize(ref, W, H, "area", "center")
                refs.append(pad_to_patch_size(ref.to(x), (patch, patch), padding_mode="replicate"))
                ref_grids.append((ref.shape[-2] // patch, ref.shape[-1] // patch))

        img = rearrange(x, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)
        img = self.first(img)

        if _edit:
            refs = [rearrange(r, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch) for r in refs]
            refs = [self.first(r) for r in refs]

        t = self.tmlp(timestep_embedding(timesteps, self.tdim).unsqueeze(1).to(img.dtype))
        tvec = self.tproj(t)

        context = self.txtfusion(context, mask=None, transformer_options=transformer_options)
        context = self.txtmlp(context)

        txtlen, imglen = context.shape[1], img.shape[1]
        if _edit:
            reflen = sum(ref.shape[1] for ref in refs)
            combined = torch.cat((context, *refs, img), dim=1)
        else:
            reflen = 0
            combined = torch.cat((context, img), dim=1)

        token_weights = transformer_options.get(TOKEN_WEIGHTS)
        has_attention_bias = transformer_options.get(HAS_ATTENTION_BIAS, False)
        if token_weights is not None:
            if token_weights.ndim != 3 or token_weights.shape[0] != bs or token_weights.shape[1] != txtlen or token_weights.shape[2] != 2:
                raise ValueError(f"Krea 2 prompt weights have shape {tuple(token_weights.shape)}, expected ({bs}, {txtlen}, 2)")

            token_weights = token_weights.to(device=context.device, dtype=torch.float32)
            non_text_length = combined.shape[1] - txtlen
            if non_text_length > 0:
                neutral_weights = torch.zeros((bs, non_text_length, 2), device=context.device, dtype=token_weights.dtype)
                neutral_weights[..., 0] = 1.0
                token_weights = torch.cat((token_weights, neutral_weights), dim=1)

        device = combined.device
        txtpos = torch.zeros(bs, txtlen, 3, device=device, dtype=torch.float32)

        if _edit:
            refids = [_imgids(bs, i + 1, gh, gw, device) for i, (gh, gw) in enumerate(ref_grids)]
            imgids = _imgids(bs, 0, h_, w_, device)
            pos = torch.cat((txtpos, *refids, imgids), dim=1)
        else:
            imgids = torch.zeros(h_, w_, 3, device=device, dtype=torch.float32)
            imgids[..., 1] = torch.arange(h_, device=device, dtype=torch.float32)[:, None]
            imgids[..., 2] = torch.arange(w_, device=device, dtype=torch.float32)[None, :]
            imgpos = imgids.reshape(1, h_ * w_, 3).repeat(bs, 1, 1)
            pos = torch.cat((txtpos, imgpos), dim=1)

        freqs = self.pe_embedder(pos)

        for block in self.blocks:
            combined = block(
                combined,
                tvec,
                freqs,
                None,
                transformer_options=transformer_options,
                token_weights=token_weights,
                has_attention_bias=has_attention_bias,
            )

        out = self.last(combined[:, txtlen + reflen : txtlen + reflen + imglen], t)
        out = rearrange(out, "b (h w) (c ph pw) -> b c (h ph) (w pw)", h=h_, w=w_, ph=patch, pw=patch, c=self.channels)
        out = out[:, :, :H_orig, :W_orig]

        return out.unsqueeze(2)
