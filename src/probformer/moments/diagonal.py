"""Shared first-order diagonal rules adapted from the existing Wan PoC.

Source: self-refine-video/functions/moment_wan.py. Kept task-local so image
experiments do not change or depend on the video implementation at runtime.
"""

from dataclasses import dataclass
from typing import Optional
import math
import torch
import torch.nn.functional as F


def _var(value):
    raw = value.float()
    if not bool(torch.isfinite(raw).all()):
        raise FloatingPointError("Nonfinite SD3 moment variance.")
    return raw.clamp_min(0)


def _cov(value, va, vb):
    raw = value.float()
    if not bool(torch.isfinite(raw).all()):
        raise FloatingPointError("Nonfinite SD3 paired covariance.")
    bound = torch.sqrt(_var(va)) * torch.sqrt(_var(vb))
    return raw.clamp(-bound, bound)


@dataclass
class PairedMomentState:
    cond_mean: torch.Tensor
    cond_var: torch.Tensor
    uncond_mean: torch.Tensor
    uncond_var: torch.Tensor
    cross_cov: torch.Tensor
    group_size: Optional[int] = None


def _group_tensor(tensor, group_size, dim=-1):
    if group_size is None:
        return tensor
    dim = dim % tensor.ndim
    width = tensor.shape[dim]
    if width < group_size or width % group_size:
        return tensor
    shape = list(tensor.shape)
    shape[dim : dim + 1] = [width // group_size, group_size]
    grouped = tensor.reshape(shape).mean(dim + 1, keepdim=True)
    return grouped.expand(shape).reshape(tensor.shape)


def _grouped(state, dim=-1):
    if state.group_size is None:
        return state
    vc = _group_tensor(state.cond_var, state.group_size, dim)
    vu = _group_tensor(state.uncond_var, state.group_size, dim)
    cov = _group_tensor(state.cross_cov, state.group_size, dim)
    return PairedMomentState(
        state.cond_mean,
        vc,
        state.uncond_mean,
        vu,
        _cov(cov, vc, vu),
        state.group_size,
    )


def _cast_means(state, dtype):
    return PairedMomentState(
        state.cond_mean.to(dtype),
        state.cond_var,
        state.uncond_mean.to(dtype),
        state.uncond_var,
        state.cross_cov,
        state.group_size,
    )


def linear_paired(module, state):
    vc = _var(F.linear(state.cond_var.float(), module.weight.float().square()))
    vu = _var(F.linear(state.uncond_var.float(), module.weight.float().square()))
    cov = F.linear(state.cross_cov.float(), module.weight.float().square())
    return _grouped(
        PairedMomentState(
            module(state.cond_mean),
            vc,
            module(state.uncond_mean),
            vu,
            _cov(cov, vc, vu),
            state.group_size,
        )
    )


def _ln_stats(mean, eps):
    centered = mean.float() - mean.float().mean(-1, keepdim=True)
    q = centered.square().mean(-1, keepdim=True) + float(eps)
    return centered * torch.rsqrt(q), q


def _ln_var(mean, variance, weight, eps):
    x, q = _ln_stats(mean, eps)
    d = mean.shape[-1]
    v = variance.float()
    s0 = v.sum(-1, keepdim=True)
    s1 = (v * x).sum(-1, keepdim=True)
    s2 = (v * x.square()).sum(-1, keepdim=True)
    out = v * (1 - 2 * (1 + x.square()) / d)
    out += (s0 + 2 * x * s1 + x.square() * s2) / (d * d)
    if weight is not None:
        out *= weight.float().square()
    return _var(out / q)


def _ln_cross(mc, mu, covariance, weight, eps):
    a, qa = _ln_stats(mc, eps)
    b, qb = _ln_stats(mu, eps)
    d = mc.shape[-1]
    c = covariance.float()
    s0 = c.sum(-1, keepdim=True)
    sa = (c * a).sum(-1, keepdim=True)
    sb = (c * b).sum(-1, keepdim=True)
    sab = (c * a * b).sum(-1, keepdim=True)
    out = c * (1 - (2 + a.square() + b.square()) / d)
    out += (s0 + a * sa + b * sb + a * b * sab) / (d * d)
    if weight is not None:
        out *= weight.float().square()
    return out / torch.sqrt(qa * qb)


def layer_norm_paired(module, state):
    mc = module(state.cond_mean.float())
    mu = module(state.uncond_mean.float())
    weight = getattr(module, "weight", None)
    vc = _ln_var(state.cond_mean, state.cond_var, weight, module.eps)
    vu = _ln_var(state.uncond_mean, state.uncond_var, weight, module.eps)
    cov = _ln_cross(state.cond_mean, state.uncond_mean, state.cross_cov, weight, module.eps)
    return _grouped(
        PairedMomentState(
            mc,
            vc,
            mu,
            vu,
            _cov(cov, vc, vu),
            state.group_size,
        )
    )


def _gelu_gain(x, approximate):
    x = x.float()
    if approximate == "tanh":
        a = math.sqrt(2 / math.pi)
        inner = a * (x + 0.044715 * x.pow(3))
        t = torch.tanh(inner)
        return 0.5 * (1 + t) + 0.5 * x * (1 - t.square()) * a * (1 + 0.134145 * x.square())
    pdf = torch.exp(-0.5 * x.square()) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1 + torch.erf(x / math.sqrt(2)))
    return cdf + x * pdf


def gelu_paired(state, approximate="none"):
    gc, gu = _gelu_gain(state.cond_mean, approximate), _gelu_gain(state.uncond_mean, approximate)
    vc, vu = _var(gc.square() * state.cond_var), _var(gu.square() * state.uncond_var)
    cov = gc * gu * state.cross_cov.float()
    return _grouped(
        PairedMomentState(
            F.gelu(state.cond_mean, approximate=approximate),
            vc,
            F.gelu(state.uncond_mean, approximate=approximate),
            vu,
            _cov(cov, vc, vu),
            state.group_size,
        )
    )


def affine_paired(state, sc, shc=None, su=None, shu=None):
    su = sc if su is None else su
    shu = shc if shu is None else shu
    mc = state.cond_mean * sc + (0 if shc is None else shc)
    mu = state.uncond_mean * su + (0 if shu is None else shu)
    vc, vu = _var(state.cond_var * sc.float().square()), _var(state.uncond_var * su.float().square())
    return _grouped(
        PairedMomentState(
            mc,
            vc,
            mu,
            vu,
            _cov(state.cross_cov.float() * sc.float() * su.float(), vc, vu),
            state.group_size,
        )
    )


def residual_paired(left, right):
    vc, vu = _var(left.cond_var + right.cond_var), _var(left.uncond_var + right.uncond_var)
    return _grouped(
        PairedMomentState(
            left.cond_mean + right.cond_mean,
            vc,
            left.uncond_mean + right.uncond_mean,
            vu,
            _cov(left.cross_cov + right.cross_cov, vc, vu),
            left.group_size,
        )
    )


def _softmax_var(attention, variance):
    total = (attention.square() * variance).sum(-1, keepdim=True)
    return _var(attention.square() * (total + (1 - 2 * attention) * variance))


def _softmax_cov(ac, au, covariance):
    total = (ac * au * covariance).sum(-1, keepdim=True)
    return ac * au * (total + (1 - ac - au) * covariance)


def attention_moments_eager(values, max_score_elements):
    qc, kc, valuec, qvc, kvc, vvc, qu, ku, valueu, qvu, kvu, vvu, qcov, kcov, vcov = values
    elements = qc.shape[0] * qc.shape[1] * qc.shape[2] * kc.shape[2]
    if elements > max_score_elements:
        raise RuntimeError(
            f"Eager attention would materialize {elements} scores; use blockwise backend."
        )
    scale = qc.shape[-1] ** -0.5
    ac = torch.softmax((qc.float() @ kc.float().transpose(-1, -2)) * scale, -1)
    au = torch.softmax((qu.float() @ ku.float().transpose(-1, -2)) * scale, -1)
    zvc = scale**2 * (
        qvc.float() @ kc.float().square().transpose(-1, -2)
        + qc.float().square() @ kvc.float().transpose(-1, -2)
    )
    zvu = scale**2 * (
        qvu.float() @ ku.float().square().transpose(-1, -2)
        + qu.float().square() @ kvu.float().transpose(-1, -2)
    )
    zcov = scale**2 * (
        qcov.float() @ (kc.float() * ku.float()).transpose(-1, -2)
        + (qc.float() * qu.float()) @ kcov.float().transpose(-1, -2)
    )
    avc, avu, acov = _softmax_var(ac, zvc), _softmax_var(au, zvu), _softmax_cov(ac, au, zcov)
    mc, mu = ac.to(valuec.dtype) @ valuec, au.to(valueu.dtype) @ valueu
    ovc = ac.square() @ vvc.float() + avc @ valuec.float().square()
    ovu = au.square() @ vvu.float() + avu @ valueu.float().square()
    ocov = (ac * au) @ vcov.float() + acov @ (valuec.float() * valueu.float())
    ovc, ovu = _var(ovc), _var(ovu)
    return mc, ovc, mu, ovu, _cov(ocov, ovc, ovu)


def feed_forward_paired(module, state):
    activation = module.net[0]
    state = linear_paired(activation.proj, state)
    state = gelu_paired(state, getattr(activation, "approximate", "none"))
    return linear_paired(module.net[2], state)
