"""SD3 MMDiT diagonal moments around native representative activations.

First-order diagonal closure, independent residual closure, paired CFG covariance.
This is a noise-sensitivity descriptor, not calibrated posterior uncertainty.
Only original SD3 joint blocks without QK normalization/dual attention are supported.
"""

from dataclasses import replace
import torch
import torch.nn.functional as F

from ..moments.diagonal import (
    PairedMomentState,
    _cast_means,
    _cov,
    _var,
    affine_paired,
    attention_moments_eager,
    feed_forward_paired,
    layer_norm_paired,
    linear_paired,
    residual_paired,
)


def values(state):
    return (state.cond_mean, state.cond_var, state.uncond_mean, state.uncond_var, state.cross_cov)


def map_state(state, fn):
    return PairedMomentState(*(fn(x) for x in values(state)))


def concat_states(a, b, dim=1):
    return PairedMomentState(*(torch.cat((x, y), dim=dim) for x, y in zip(values(a), values(b))))


def validate_sd3(model):
    if model.training:
        raise ValueError("SD3 propagation requires eval mode.")
    if model.config.qk_norm is not None or model.config.dual_attention_layers:
        raise NotImplementedError("Use SD3 Medium; SD3.5 QK norm/dual attention is unsupported.")
    if getattr(model, "peft_config", None):
        raise NotImplementedError("Active LoRA adapters are unsupported.")
    for block in model.transformer_blocks:
        if (
            block.use_dual_attention
            or block.attn.norm_q is not None
            or block.attn.norm_k is not None
            or type(block.attn.processor).__name__ != "JointAttnProcessor2_0"
            or getattr(block.attn, "fused_projections", False)
        ):
            raise NotImplementedError("Only native SD3 JointAttnProcessor2_0 is supported.")


def ada_zero(module, state, temb_c, temb_u):
    mc = module.linear(module.silu(temb_c)).chunk(6, dim=1)
    mu = module.linear(module.silu(temb_u)).chunk(6, dim=1)
    branch = affine_paired(
        layer_norm_paired(module.norm, state),
        1 + mc[1][:, None],
        mc[0][:, None],
        1 + mu[1][:, None],
        mu[0][:, None],
    )
    return _cast_means(branch, state.cond_mean.dtype), mc, mu


def ada_continuous(module, state, temb_c, temb_u):
    dtype = state.cond_mean.dtype
    sc, shc = module.linear(module.silu(temb_c).to(dtype)).chunk(2, dim=1)
    su, shu = module.linear(module.silu(temb_u).to(dtype)).chunk(2, dim=1)
    return _cast_means(
        affine_paired(
            layer_norm_paired(module.norm, state),
            1 + sc[:, None],
            shc[:, None],
            1 + su[:, None],
            shu[:, None],
        ),
        dtype,
    )


def joint_attention(module, image, text, query_chunk):
    """Exact query chunking of the diagonal attention rule, full key softmax.

    Memory is O(heads * query_chunk * all_tokens), rather than a full NxN map.
    No attention keys are dropped. Native SDPA supplies representative means.
    """
    n_image = image.cond_mean.shape[1]
    projected = []
    for image_proj, text_proj in (
        (module.to_q, module.add_q_proj),
        (module.to_k, module.add_k_proj),
        (module.to_v, module.add_v_proj),
    ):
        projected.append(
            map_state(
                concat_states(linear_paired(image_proj, image), linear_paired(text_proj, text)),
                lambda x: x.unflatten(-1, (module.heads, -1)).transpose(1, 2),
            )
        )
    q, k, v = projected
    raw = (
        q.cond_mean,
        k.cond_mean,
        v.cond_mean,
        q.cond_var,
        k.cond_var,
        v.cond_var,
        q.uncond_mean,
        k.uncond_mean,
        v.uncond_mean,
        q.uncond_var,
        k.uncond_var,
        v.uncond_var,
        q.cross_cov,
        k.cross_cov,
        v.cross_cov,
    )
    chunks = []
    for start in range(0, q.cond_mean.shape[2], query_chunk):
        stop = start + query_chunk
        chunk = tuple(x[:, :, start:stop] if i in (0, 3, 6, 9, 12) else x for i, x in enumerate(raw))
        out = attention_moments_eager(chunk, max_score_elements=2**63 - 1)
        # SDPA is also the native SD3 representative attention operation.
        mc = F.scaled_dot_product_attention(chunk[0], k.cond_mean, v.cond_mean)
        mu = F.scaled_dot_product_attention(chunk[6], k.uncond_mean, v.uncond_mean)
        chunks.append(PairedMomentState(mc, out[1], mu, out[3], out[4]))
    merged = PairedMomentState(*(torch.cat([values(s)[i] for s in chunks], dim=2) for i in range(5)))
    merged = map_state(merged, lambda x: x.transpose(1, 2).flatten(2, 3))
    image_out = map_state(merged, lambda x: x[:, :n_image])
    text_out = map_state(merged, lambda x: x[:, n_image:])
    image_out = linear_paired(module.to_out[0], image_out)
    if not module.context_pre_only:
        text_out = linear_paired(module.to_add_out, text_out)
    return image_out, text_out


def mlp_update(state, module, norm, mc, mu):
    dtype = state.cond_mean.dtype
    branch = affine_paired(
        layer_norm_paired(norm, state),
        1 + mc[4][:, None],
        mc[3][:, None],
        1 + mu[4][:, None],
        mu[3][:, None],
    )
    branch = feed_forward_paired(module, _cast_means(branch, dtype))
    branch = affine_paired(branch, mc[5][:, None], su=mu[5][:, None])
    return _cast_means(residual_paired(state, branch), dtype)


def propagate_block(block, image, text, temb_c, temb_u, query_chunk):
    norm_image, mc, mu = ada_zero(block.norm1, image, temb_c, temb_u)
    if block.context_pre_only:
        norm_text = ada_continuous(block.norm1_context, text, temb_c, temb_u)
    else:
        norm_text, tc, tu = ada_zero(block.norm1_context, text, temb_c, temb_u)
    ai, at = joint_attention(block.attn, norm_image, norm_text, query_chunk)
    image_out = residual_paired(image, affine_paired(ai, mc[2][:, None], su=mu[2][:, None]))
    image_out = mlp_update(image_out, block.ff, block.norm2, mc, mu)
    if block.context_pre_only:
        text_out = None
    else:
        text_out = residual_paired(text, affine_paired(at, tc[2][:, None], su=tu[2][:, None]))
        text_out = mlp_update(text_out, block.ff_context, block.norm2_context, tc, tu)
    # Re-anchor every block to the native paired forward; FP32 moment arithmetic
    # must never drift/change the actual representative path, including BF16.
    native_t, native_i = block(
        torch.cat((image.uncond_mean, image.cond_mean)),
        torch.cat((text.uncond_mean, text.cond_mean)),
        torch.cat((temb_u, temb_c)),
    )
    iu, ic = native_i.chunk(2)
    image_out = replace(image_out, cond_mean=ic, uncond_mean=iu)
    if text_out is not None:
        tu_mean, tc_mean = native_t.chunk(2)
        text_out = replace(text_out, cond_mean=tc_mean, uncond_mean=tu_mean)
    return image_out, text_out


def unpatch(model, tensor, height, width):
    patch = model.config.patch_size
    h, w = height // patch, width // patch
    tensor = tensor.reshape(tensor.shape[0], h, w, patch, patch, model.out_channels)
    return torch.einsum("nhwpqc->nchpwq", tensor).reshape(
        tensor.shape[0], model.out_channels, height, width
    )


@torch.inference_mode()
def propagate_suffix(model, image, text, temb, start_layer, height, width, query_chunk=64):
    validate_sd3(model)
    temb_u, temb_c = temb.chunk(2)
    trace = []
    for index in range(start_layer, len(model.transformer_blocks)):
        image, text = propagate_block(
            model.transformer_blocks[index], image, text, temb_c, temb_u, query_chunk
        )
        trace.append(
            {
                "block": index,
                "image_variance_mean": float(image.cond_var.mean()),
                "image_variance_max": float(image.cond_var.max()),
                "text_variance_mean": None if text is None else float(text.cond_var.mean()),
            }
        )
    state = ada_continuous(model.norm_out, image, temb_c, temb_u)
    state = linear_paired(model.proj_out, state)
    # Anchor output normalization/projection too.
    native = model.proj_out(model.norm_out(torch.cat((image.uncond_mean, image.cond_mean)), temb))
    nu, nc = native.chunk(2)
    state = replace(state, cond_mean=nc, uncond_mean=nu)
    return map_state(state, lambda x: unpatch(model, x, height, width)), trace


def guided_variance(state, guidance):
    covariance = _cov(state.cross_cov, state.cond_var, state.uncond_var)
    return _var(
        guidance**2 * state.cond_var
        + (1 - guidance) ** 2 * state.uncond_var
        + 2 * guidance * (1 - guidance) * covariance
    )
