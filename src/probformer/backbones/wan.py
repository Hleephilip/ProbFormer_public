"""Native Wan token boundaries and diagonal propagation for paired CFG branches."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from diffusers.models.attention_dispatch import dispatch_attention_fn

from ..moments.diagonal import (
    PairedMomentState,
    _cast_means,
    _cov,
    _var,
    affine_paired,
    gelu_paired,
    layer_norm_paired,
    linear_paired,
    residual_paired,
)
from ..moments.wan_attention import attention_variances


@dataclass(frozen=True)
class WanContext:
    latent_shape: tuple
    patch_size: tuple
    rotary: object
    cond: tuple
    uncond: tuple


def validate_boundary(model, layer):
    if not isinstance(layer, int) or not 0 <= layer <= len(model.blocks):
        raise ValueError(f"Boundary must be an integer in [0, {len(model.blocks)}].")


@torch.inference_mode()
def prepare_context(model, latent, timestep, cond, uncond=None):
    if getattr(model.config, "image_dim", None) is not None:
        raise NotImplementedError("Wan boundaries support T2V only.")
    patch = tuple(model.config.patch_size)
    if any(size % p for size, p in zip(latent.shape[2:], patch)):
        raise ValueError("Latent dimensions must be divisible by patch size.")
    seq_len = timestep.shape[1] if timestep.ndim == 2 else None
    time_arg = timestep.flatten() if seq_len is not None else timestep

    def branch(text):
        temb, projection, encoded, image = model.condition_embedder(
            time_arg, text, None, timestep_seq_len=seq_len
        )
        if image is not None:
            raise NotImplementedError("Image conditioning is unsupported.")
        projection = projection.unflatten(1 if seq_len is None else 2, (6, -1))
        return temb, projection, encoded

    return WanContext(
        tuple(latent.shape),
        patch,
        model.rope(latent),
        branch(cond),
        branch(cond if uncond is None else uncond),
    )


@torch.inference_mode()
def native_prefix(model, latent, context, stop_layer, branch="cond"):
    validate_boundary(model, stop_layer)
    _, projection, encoded = getattr(context, branch)
    hidden = (
        model.patch_embedding(latent.to(model.patch_embedding.weight.dtype)).flatten(2).transpose(1, 2)
    )
    for block in model.blocks[:stop_layer]:
        hidden = block(hidden, encoded, projection, context.rotary)
    return hidden


def unpatch(tokens, context):
    batch, _, frames, height, width = context.latent_shape
    pt, ph, pw = context.patch_size
    tokens = tokens.reshape(batch, frames // pt, height // ph, width // pw, pt, ph, pw, -1)
    tokens = tokens.permute(0, 7, 1, 4, 2, 5, 3, 6)
    return tokens.flatten(6, 7).flatten(4, 5).flatten(2, 3)


@contextmanager
def capture_boundary(model, layer, sink, branch):
    """Scoped read-only capture, including cleanup when native forward raises."""
    validate_boundary(model, layer)
    module = model.patch_embedding if layer == 0 else model.blocks[layer - 1]

    def hook(_module, _args, output):
        tokens = output.flatten(2).transpose(1, 2) if layer == 0 else output
        sink[branch] = tokens.detach().clone()

    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def _rms_stats(mean, eps):
    q = mean.float().square().mean(-1, keepdim=True) + float(eps)
    return mean.float() * torch.rsqrt(q), q


def _rms_var(mean, variance, weight, eps, *, stats=None):
    x, q = _rms_stats(mean, eps) if stats is None else stats
    d = mean.shape[-1]
    v = variance.float()
    s2 = (v * x.square()).sum(-1, keepdim=True)
    out = v * (1 - 2 * x.square() / d) + x.square() * s2 / (d * d)
    if weight is not None:
        out *= weight.float().square()
    return _var(out / q)


def _rms_cross(mc, mu, covariance, weight, eps, *, cond_stats=None, uncond_stats=None):
    a, qa = _rms_stats(mc, eps) if cond_stats is None else cond_stats
    b, qb = _rms_stats(mu, eps) if uncond_stats is None else uncond_stats
    d = mc.shape[-1]
    c = covariance.float()
    sab = (c * a * b).sum(-1, keepdim=True)
    out = c * (1 - (a.square() + b.square()) / d) + a * b * sab / (d * d)
    if weight is not None:
        out *= weight.float().square()
    return out / torch.sqrt(qa * qb)


def rms_norm_paired(module, state):
    c = _rms_stats(state.cond_mean, module.eps)
    u = _rms_stats(state.uncond_mean, module.eps)
    vc = _rms_var(state.cond_mean, state.cond_var, module.weight, module.eps, stats=c)
    vu = _rms_var(state.uncond_mean, state.uncond_var, module.weight, module.eps, stats=u)
    cov = _rms_cross(
        state.cond_mean,
        state.uncond_mean,
        state.cross_cov,
        module.weight,
        module.eps,
        cond_stats=c,
        uncond_stats=u,
    )
    return PairedMomentState(
        module(state.cond_mean), vc, module(state.uncond_mean), vu, _cov(cov, vc, vu)
    )


def rope_paired(state, rotary_emb):
    cos, sin = rotary_emb

    def mean_fn(x):
        x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
        c, s = cos[..., 0::2].to(x.device), sin[..., 1::2].to(x.device)
        out = torch.empty_like(x)
        out[..., 0::2], out[..., 1::2] = x1 * c - x2 * s, x1 * s + x2 * c
        return out

    def moment_fn(x):
        x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
        c2 = cos[..., 0::2].to(x.device, torch.float32).square()
        s2 = sin[..., 1::2].to(x.device, torch.float32).square()
        out = torch.empty_like(x, dtype=torch.float32)
        out[..., 0::2], out[..., 1::2] = (
            x1.float() * c2 + x2.float() * s2,
            x1.float() * s2 + x2.float() * c2,
        )
        return out

    vc, vu = _var(moment_fn(state.cond_var)), _var(moment_fn(state.uncond_var))
    return PairedMomentState(
        mean_fn(state.cond_mean),
        vc,
        mean_fn(state.uncond_mean),
        vu,
        _cov(moment_fn(state.cross_cov), vc, vu),
        state.group_size,
    )


def attention_paired(module, state, encoder_cond, encoder_uncond, rotary_emb, backend):
    if getattr(module, "fused_projections", False):
        raise NotImplementedError("Fused QKV projections are unsupported.")
    q = rms_norm_paired(module.norm_q, linear_paired(module.to_q, state))
    if encoder_cond is None:
        key = linear_paired(module.to_k, state)
        value = linear_paired(module.to_v, state)
    else:
        kc, ku = module.to_k(encoder_cond), module.to_k(encoder_uncond)
        vc, vu = module.to_v(encoder_cond), module.to_v(encoder_uncond)
        key = PairedMomentState(
            kc,
            torch.zeros_like(kc, dtype=torch.float32),
            ku,
            torch.zeros_like(ku, dtype=torch.float32),
            torch.zeros_like(kc, dtype=torch.float32),
            state.group_size,
        )
        value = PairedMomentState(
            vc,
            torch.zeros_like(vc, dtype=torch.float32),
            vu,
            torch.zeros_like(vu, dtype=torch.float32),
            torch.zeros_like(vc, dtype=torch.float32),
            state.group_size,
        )
    key = rms_norm_paired(module.norm_k, key)
    h = module.heads

    def split_heads(moment_state):
        values = (
            moment_state.cond_mean,
            moment_state.cond_var,
            moment_state.uncond_mean,
            moment_state.uncond_var,
            moment_state.cross_cov,
        )
        return PairedMomentState(
            *(x.unflatten(2, (h, -1)) for x in values),
            moment_state.group_size,
        )

    q, key, value = split_heads(q), split_heads(key), split_heads(value)
    if rotary_emb is not None:
        q, key = rope_paired(q, rotary_emb), rope_paired(key, rotary_emb)
    raw = (
        q.cond_mean,
        key.cond_mean,
        value.cond_mean,
        q.cond_var,
        key.cond_var,
        value.cond_var,
        q.uncond_mean,
        key.uncond_mean,
        value.uncond_mean,
        q.uncond_var,
        key.uncond_var,
        value.uncond_var,
        q.cross_cov,
        key.cross_cov,
        value.cross_cov,
    )
    values = tuple(x.transpose(1, 2) for x in raw)
    processor = module.processor
    native_kwargs = {
        "attn_mask": None,
        "dropout_p": 0.0,
        "is_causal": False,
        "backend": getattr(processor, "_attention_backend", None),
    }
    mc = dispatch_attention_fn(q.cond_mean, key.cond_mean, value.cond_mean, **native_kwargs).flatten(
        2, 3
    )
    mu = dispatch_attention_fn(
        q.uncond_mean, key.uncond_mean, value.uncond_mean, **native_kwargs
    ).flatten(2, 3)
    vc, vu, cov = attention_variances(values, backend)

    def merge_heads(tensor):
        return tensor.transpose(1, 2).flatten(2, 3)

    output = PairedMomentState(mc, merge_heads(vc), mu, merge_heads(vu), merge_heads(cov))
    return linear_paired(module.to_out[0], output)


def feed_forward_paired(module, state):
    activation = module.net[0]
    projected = linear_paired(activation.proj, state)
    # Bound temporary FP32 GELU tensors for the 81-frame video grid.
    names = ("cond_mean", "cond_var", "uncond_mean", "uncond_var", "cross_cov")
    buffers = [torch.empty_like(getattr(projected, name)) for name in names]
    for start in range(0, projected.cond_mean.shape[1], 256):
        chunk = slice(start, start + 256)
        part = PairedMomentState(*(getattr(projected, name)[:, chunk] for name in names))
        result = gelu_paired(part, activation.approximate)
        for target, name in zip(buffers, names):
            target[:, chunk] = getattr(result, name)
    del projected, part, result
    return linear_paired(module.net[2], PairedMomentState(*buffers))


def _modulations(block, projection):
    if projection.ndim == 4:
        values = (block.scale_shift_table.unsqueeze(0) + projection.float()).chunk(6, 2)
        return tuple(x.squeeze(2) for x in values)
    return (block.scale_shift_table + projection.float()).chunk(6, 1)


def propagate_block(block, state, encc, encu, tpc, tpu, rotary, backend):
    sc, zc, gc, csc, czc, cgc = _modulations(block, tpc)
    su, zu, gu, csu, czu, cgu = _modulations(block, tpu)
    hidden_dtype = state.cond_mean.dtype
    branch = affine_paired(layer_norm_paired(block.norm1, state), 1 + zc, sc, 1 + zu, su)
    branch = _cast_means(branch, hidden_dtype)
    branch = attention_paired(
        block.attn1,
        branch,
        None,
        None,
        rotary,
        backend,
    )
    state = residual_paired(state, affine_paired(branch, gc, None, gu, None))
    state = _cast_means(state, hidden_dtype)
    branch = (
        state if isinstance(block.norm2, torch.nn.Identity) else layer_norm_paired(block.norm2, state)
    )
    branch = _cast_means(branch, hidden_dtype)
    branch = attention_paired(
        block.attn2,
        branch,
        encc,
        encu,
        None,
        backend,
    )
    state = residual_paired(state, branch)
    branch = affine_paired(layer_norm_paired(block.norm3, state), 1 + czc, csc, 1 + czu, csu)
    branch = _cast_means(branch, hidden_dtype)
    branch = affine_paired(feed_forward_paired(block.ffn, branch), cgc, None, cgu, None)
    state = _cast_means(residual_paired(state, branch), hidden_dtype)
    return state


def propagate_suffix(model, state, context, start_layer, backend):
    tembc, tpc, encc = context.cond
    tembu, tpu, encu = context.uncond
    for block in model.blocks[start_layer:]:
        state = propagate_block(block, state, encc, encu, tpc, tpu, context.rotary, backend)
    shc, scc = (model.scale_shift_table + tembc.unsqueeze(1)).chunk(2, 1)
    shu, scu = (model.scale_shift_table + tembu.unsqueeze(1)).chunk(2, 1)
    state = affine_paired(layer_norm_paired(model.norm_out, state), 1 + scc, shc, 1 + scu, shu)
    state = linear_paired(model.proj_out, _cast_means(state, model.proj_out.weight.dtype))
    return (
        unpatch(state.cond_var, context),
        unpatch(state.uncond_var, context),
        unpatch(state.cross_cov, context),
    )
