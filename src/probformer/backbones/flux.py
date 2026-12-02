"""Merge-free FLUX moments. Common rules are the SD3 marginal equations.

RMSNorm, RoPE and tiled W² are adapted from imp_tome/tomesd/flux_moment.py.
Native activations are re-anchored after every block. This diagonal descriptor
omits cross-channel/token, QK, AV and residual/parallel-branch covariance.
"""

import weakref
from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from diffusers.models.embeddings import apply_rotary_emb

from ..moments.diagonal import _gelu_gain, _ln_var, _softmax_var, _var


@dataclass
class Moment:
    mean: torch.Tensor
    variance: torch.Tensor


class GainCache:
    def __init__(self, tile_mib=64, cache_mib=256):
        if not 1 <= tile_mib <= 64 or cache_mib < 0:
            raise ValueError("Require tile MiB in [1,64] and nonnegative cache MiB.")
        self.tile_bytes, self.limit = tile_mib * 1024**2, cache_mib * 1024**2
        self.entries = OrderedDict()
        self.bytes = self.peak_bytes = self.peak_tile_bytes = 0

    def clear(self):
        self.entries.clear()
        self.bytes = 0

    def linear(self, variance, weight):
        rows = max(1, self.tile_bytes // (weight.shape[1] * 4))
        result = torch.empty(
            (*variance.shape[:-1], weight.shape[0]),
            device=variance.device,
            dtype=torch.float32,
        )
        for start in range(0, weight.shape[0], rows):
            stop = min(start + rows, weight.shape[0])
            version = 0 if torch.is_inference(weight) else weight._version
            key = (id(weight), version, str(weight.device), start, stop)
            entry = self.entries.get(key)
            if entry is not None and entry[0]() is weight:
                self.entries.move_to_end(key)
                gain = entry[1]
            else:
                gain = weight[start:stop].detach().to(dtype=torch.float32, copy=True).square_()
                size = gain.numel() * 4
                self.peak_tile_bytes = max(self.peak_tile_bytes, size)
                if size <= self.limit:
                    while self.entries and self.bytes + size > self.limit:
                        _, (_, old) = self.entries.popitem(last=False)
                        self.bytes -= old.numel() * 4
                    self.entries[key] = (weakref.ref(weight), gain)
                    self.bytes += size
                    self.peak_bytes = max(self.peak_bytes, self.bytes)
            result[..., start:stop] = F.linear(variance.float(), gain)
        return _var(result)


def blocks(model):
    return list(model.transformer_blocks) + list(model.single_transformer_blocks)


def validate_flux(model):
    if model.training:
        raise ValueError("FLUX moments require eval mode.")
    if not model.config.guidance_embeds:
        raise ValueError("Only guidance-distilled FLUX.1-dev is supported.")
    if next(model.parameters()).dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("FLUX moments support FP32/BF16 only.")
    if getattr(model, "peft_config", None) or getattr(model, "_cache_config", None):
        raise ValueError("Active adapters/transformer caches are unsupported.")
    for block in blocks(model):
        if type(block.attn.processor).__name__ != "FluxAttnProcessor":
            raise ValueError("Only native FluxAttnProcessor is supported.")
        if getattr(block.attn, "fused_projections", False):
            raise ValueError("Fused QKV projections are unsupported.")


def context(model, kwargs):
    image = model.x_embedder(kwargs["hidden_states"])
    timestep = kwargs["timestep"].to(image.dtype) * 1000
    guidance = kwargs["guidance"].to(image.dtype) * 1000
    temb = model.time_text_embed(timestep, guidance, kwargs["pooled_projections"])
    text = model.context_embedder(kwargs["encoder_hidden_states"])
    rope = model.pos_embed(torch.cat((kwargs["txt_ids"], kwargs["img_ids"]), dim=0))
    return image, text, temb, rope


def prefix(model, kwargs, boundary):
    image, text, temb, rope = context(model, kwargs)
    for block in blocks(model)[:boundary]:
        text, image = block(
            hidden_states=image,
            encoder_hidden_states=text,
            temb=temb,
            image_rotary_emb=rope,
        )
    return image, text, temb, rope


def native_prediction(model, kwargs, boundary=None):
    captured = {}
    handle = None
    if boundary is not None and boundary > 0:

        def capture(_module, _args, output):
            captured["text"], captured["image"] = output

        handle = blocks(model)[boundary - 1].register_forward_hook(capture)
    try:
        result = model(**kwargs, return_dict=False)[0]
    finally:
        if handle is not None:
            handle.remove()
    if boundary == 0:
        image, text, _, _ = context(model, kwargs)
        captured.update(image=image, text=text)
    return result, captured


def rms_variance(mean, variance, module):
    x, v = mean.float(), variance.float()
    d = x.shape[-1]
    r2 = x.square().mean(-1, keepdim=True) + module.eps
    result = v - 2 * x.square() * v / (d * r2)
    result += x.square() * (x.square() * v).sum(-1, keepdim=True) / (d * d * r2.square())
    return _var(result / r2) * module.weight.float().square()


def rope_variance(variance, rope):
    cosine, sine = rope
    swapped = variance.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)
    return _var(
        variance * cosine[None, None].float().square() + swapped * sine[None, None].float().square()
    )


def heads(value, count):
    return value.unflatten(-1, (count, -1)).transpose(1, 2)


def attention_variance(q, k, value, qv, kv, vv, query_chunk=64, reference=False):
    if query_chunk < 1:
        raise ValueError("Query chunk must be positive.")
    q, k, value = q.float(), k.float(), value.float()
    output = torch.empty_like(value[:, :, : q.shape[2]], dtype=torch.float32)
    head_chunk = 1 if reference else 4
    scale = q.shape[-1] ** -0.5
    for h in range(0, q.shape[1], head_chunk):
        hs = slice(h, h + head_chunk)
        for start in range(0, q.shape[2], query_chunk):
            qs = slice(start, start + query_chunk)
            query = q[:, hs, qs]
            probability = torch.softmax((query @ k[:, hs].transpose(-1, -2)) * scale, -1)
            logit_var = scale**2 * (
                qv[:, hs, qs] @ k[:, hs].square().transpose(-1, -2)
                + query.square() @ kv[:, hs].transpose(-1, -2)
            )
            pv = _softmax_var(probability, logit_var)
            output[:, hs, qs] = probability.square() @ vv[:, hs] + pv @ value[:, hs].square()
    return _var(output)


def attention(module, image, text, rope, gains, query_chunk, reference, single=False):
    if single:
        mean = torch.cat((text.mean, image.mean), 1)
        variance = torch.cat((text.variance, image.variance), 1)
        extra = None
    else:
        mean, variance, extra = image.mean, image.variance, text.mean
    # Native processor supplies representative attention, with no merging.
    native = module(hidden_states=mean, encoder_hidden_states=extra, image_rotary_emb=rope)
    means, variances = [], []
    for name in ("q", "k", "v"):
        proj = getattr(module, "to_" + name)
        raw = heads(proj(mean), module.heads)
        var = heads(gains.linear(variance, proj.weight), module.heads)
        if name != "v":
            norm = getattr(module, "norm_" + name)
            var, raw = rms_variance(raw, var, norm), norm(raw)
        if not single:
            proj = getattr(module, "add_" + name + "_proj")
            traw = heads(proj(text.mean), module.heads)
            tv = heads(gains.linear(text.variance, proj.weight), module.heads)
            if name != "v":
                norm = getattr(module, "norm_added_" + name)
                tv, traw = rms_variance(traw, tv, norm), norm(traw)
            raw, var = torch.cat((traw, raw), 2), torch.cat((tv, var), 2)
        if name != "v":
            raw, var = (
                apply_rotary_emb(raw, rope, sequence_dim=2),
                rope_variance(var, rope),
            )
        means.append(raw)
        variances.append(var)
    av = attention_variance(*means, *variances, query_chunk, reference).transpose(1, 2).flatten(2)
    n = text.mean.shape[1]
    if single:
        return Moment(native[:, n:], av[:, n:]), Moment(native[:, :n], av[:, :n])
    return (
        Moment(native[0], gains.linear(av[:, n:], module.to_out[0].weight)),
        Moment(native[1], gains.linear(av[:, :n], module.to_add_out.weight)),
    )


def ada_zero(module, state, temb, single=False):
    native = module(state.mean, emb=temb)
    modulation = module.linear(module.silu(temb)).chunk(3 if single else 6, -1)
    var = _ln_var(state.mean, state.variance, None, module.norm.eps)
    var = _var(var * (1 + modulation[1][:, None]).float().square())
    return Moment(native[0], var), native[1:]


def feed_forward(module, mean, variance, gains):
    activation = module.net[0]
    projected = activation.proj(mean)
    pv = gains.linear(variance, activation.proj.weight)
    av = _var(_gelu_gain(projected, activation.approximate).square() * pv)
    return module(mean), gains.linear(av, module.net[2].weight)


def mlp_branch(block, state, modulation, gains, text=False):
    _gate, shift, scale, ff_gate = modulation
    norm = block.norm2_context if text else block.norm2
    ff = block.ff_context if text else block.ff
    mean = norm(state.mean) * (1 + scale[:, None]) + shift[:, None]
    variance = _ln_var(state.mean, state.variance, getattr(norm, "weight", None), norm.eps)
    variance = _var(variance * (1 + scale[:, None]).float().square())
    out, var = feed_forward(ff, mean, variance, gains)
    return Moment(
        state.mean + ff_gate[:, None] * out,
        _var(state.variance + ff_gate[:, None].float().square() * var),
    )


def propagate_block(
    block, image, text, temb, rope, gains, query_chunk=64, reference=False, single=False
):
    original_image, original_text = image.mean, text.mean
    if single:
        n = text.mean.shape[1]
        joint = Moment(
            torch.cat((text.mean, image.mean), 1),
            torch.cat((text.variance, image.variance), 1),
        )
        normalized, (gate,) = ada_zero(block.norm, joint, temb, single=True)
        norm_text = Moment(normalized.mean[:, :n], normalized.variance[:, :n])
        norm_image = Moment(normalized.mean[:, n:], normalized.variance[:, n:])
        ai, at = attention(block.attn, norm_image, norm_text, rope, gains, query_chunk, reference, True)
        projected = block.proj_mlp(normalized.mean)
        mv = _var(
            _gelu_gain(projected, "tanh").square()
            * gains.linear(normalized.variance, block.proj_mlp.weight)
        )
        cv = torch.cat((torch.cat((at.variance, ai.variance), 1), mv), -1)
        var = _var(
            joint.variance + gate[:, None].float().square() * gains.linear(cv, block.proj_out.weight)
        )
        iv, tv = var[:, n:], var[:, :n]
    else:
        ni, im = ada_zero(block.norm1, image, temb)
        nt, tm = ada_zero(block.norm1_context, text, temb)
        ai, at = attention(block.attn, ni, nt, rope, gains, query_chunk, reference)
        image = Moment(
            image.mean + im[0][:, None] * ai.mean,
            _var(image.variance + im[0][:, None].float().square() * ai.variance),
        )
        text = Moment(
            text.mean + tm[0][:, None] * at.mean,
            _var(text.variance + tm[0][:, None].float().square() * at.variance),
        )
        iv = mlp_branch(block, image, im, gains).variance
        tv = mlp_branch(block, text, tm, gains, text=True).variance
    native_text, native_image = block(
        hidden_states=original_image,
        encoder_hidden_states=original_text,
        temb=temb,
        image_rotary_emb=rope,
    )
    return Moment(native_image, iv), Moment(native_text, tv)
