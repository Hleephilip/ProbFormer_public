"""Two-pass diagonal self/cross-attention moments on one CUDA device."""

import torch
import triton
import triton.language as tl

from .diagonal import _cov, _var


@triton.jit
def _layout_offsets(STRIDES: tl.constexpr, INDEX: tl.constexpr, bh, position, ds, H: tl.constexpr):
    stride: tl.constexpr = STRIDES[INDEX]
    return (bh // H) * stride[0] + (bh % H) * stride[1] + position * stride[2] + ds * stride[3]


@triton.jit
def _row_stats_kernel(
    QC,
    KC,
    QVC,
    KVC,
    QU,
    KU,
    QVU,
    KVU,
    QCOV,
    KCOV,
    STATS,
    NQ,
    NK,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STRIDES: tl.constexpr,
):
    row = tl.program_id(0)
    qi = row % NQ
    bh = row // NQ
    (bh * NQ + qi) * D
    ds = tl.arange(0, D)
    qc = tl.load(QC + _layout_offsets(STRIDES, 0, bh, qi, ds, H)).to(tl.float32)
    qu = tl.load(QU + _layout_offsets(STRIDES, 6, bh, qi, ds, H)).to(tl.float32)
    qvc = tl.load(QVC + _layout_offsets(STRIDES, 3, bh, qi, ds, H)).to(tl.float32)
    qvu = tl.load(QVU + _layout_offsets(STRIDES, 9, bh, qi, ds, H)).to(tl.float32)
    qcov = tl.load(QCOV + _layout_offsets(STRIDES, 12, bh, qi, ds, H)).to(tl.float32)
    scale = 1.0 / tl.sqrt(float(D))
    scale2 = scale * scale

    mc = -float("inf")
    mu = -float("inf")
    lc = 0.0
    lu = 0.0
    cc = 0.0
    cu = 0.0
    ct = 0.0
    for start in range(0, NK, BLOCK_K):
        ks = start + tl.arange(0, BLOCK_K)
        mask = ks < NK
        (bh * NK + ks[:, None]) * D + ds[None, :]
        kc = tl.load(
            KC + _layout_offsets(STRIDES, 1, bh, ks[:, None], ds[None, :], H),
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        ku = tl.load(
            KU + _layout_offsets(STRIDES, 7, bh, ks[:, None], ds[None, :], H),
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        kvc = tl.load(
            KVC + _layout_offsets(STRIDES, 4, bh, ks[:, None], ds[None, :], H),
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        kvu = tl.load(
            KVU + _layout_offsets(STRIDES, 10, bh, ks[:, None], ds[None, :], H),
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        kcov = tl.load(
            KCOV + _layout_offsets(STRIDES, 13, bh, ks[:, None], ds[None, :], H),
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        zc = tl.sum(kc * qc[None, :], axis=1) * scale
        zu = tl.sum(ku * qu[None, :], axis=1) * scale
        zvc = tl.sum(qvc[None, :] * kc * kc + qc[None, :] * qc[None, :] * kvc, axis=1) * scale2
        zvu = tl.sum(qvu[None, :] * ku * ku + qu[None, :] * qu[None, :] * kvu, axis=1) * scale2
        zcov = tl.sum(qcov[None, :] * kc * ku + qc[None, :] * qu[None, :] * kcov, axis=1) * scale2
        next_mc = tl.maximum(mc, tl.max(tl.where(mask, zc, -float("inf")), axis=0))
        next_mu = tl.maximum(mu, tl.max(tl.where(mask, zu, -float("inf")), axis=0))
        alpha_c = tl.exp(mc - next_mc)
        alpha_u = tl.exp(mu - next_mu)
        ec = tl.where(mask, tl.exp(zc - next_mc), 0.0)
        eu = tl.where(mask, tl.exp(zu - next_mu), 0.0)
        lc = lc * alpha_c + tl.sum(ec, axis=0)
        lu = lu * alpha_u + tl.sum(eu, axis=0)
        cc = cc * alpha_c * alpha_c + tl.sum(ec * ec * zvc, axis=0)
        cu = cu * alpha_u * alpha_u + tl.sum(eu * eu * zvu, axis=0)
        ct = ct * alpha_c * alpha_u + tl.sum(ec * eu * zcov, axis=0)
        mc = next_mc
        mu = next_mu

    base = row * 7
    tl.store(STATS + base, mc)
    tl.store(STATS + base + 1, mu)
    tl.store(STATS + base + 2, lc)
    tl.store(STATS + base + 3, lu)
    tl.store(STATS + base + 4, cc / (lc * lc))
    tl.store(STATS + base + 5, cu / (lu * lu))
    tl.store(STATS + base + 6, ct / (lc * lu))


@triton.jit
def _value_moment_kernel(
    QC,
    KC,
    VC,
    QVC,
    KVC,
    VVC,
    QU,
    KU,
    VU,
    QVU,
    KVU,
    VVU,
    QCOV,
    KCOV,
    VCOV,
    STATS,
    OVC,
    OVU,
    OCOV,
    NQ,
    NK,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STRIDES: tl.constexpr,
    OUT_STRIDES: tl.constexpr,
):
    row = tl.program_id(0)
    qi = row % NQ
    bh = row // NQ
    (bh * NQ + qi) * D
    ds = tl.arange(0, D)
    qc = tl.load(QC + _layout_offsets(STRIDES, 0, bh, qi, ds, H)).to(tl.float32)
    qu = tl.load(QU + _layout_offsets(STRIDES, 6, bh, qi, ds, H)).to(tl.float32)
    qvc = tl.load(QVC + _layout_offsets(STRIDES, 3, bh, qi, ds, H)).to(tl.float32)
    qvu = tl.load(QVU + _layout_offsets(STRIDES, 9, bh, qi, ds, H)).to(tl.float32)
    qcov = tl.load(QCOV + _layout_offsets(STRIDES, 12, bh, qi, ds, H)).to(tl.float32)
    base = row * 7
    mc = tl.load(STATS + base)
    mu = tl.load(STATS + base + 1)
    lc = tl.load(STATS + base + 2)
    lu = tl.load(STATS + base + 3)
    cc = tl.load(STATS + base + 4)
    cu = tl.load(STATS + base + 5)
    ct = tl.load(STATS + base + 6)
    scale = 1.0 / tl.sqrt(float(D))
    scale2 = scale * scale

    out_vc = tl.zeros((D,), tl.float32)
    out_vu = tl.zeros((D,), tl.float32)
    out_cov = tl.zeros((D,), tl.float32)
    for start in range(0, NK, BLOCK_K):
        ks = start + tl.arange(0, BLOCK_K)
        mask = ks < NK
        (bh * NK + ks[:, None]) * D + ds[None, :]
        kc = tl.load(
            KC + _layout_offsets(STRIDES, 1, bh, ks[:, None], ds[None, :], H),
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        ku = tl.load(
            KU + _layout_offsets(STRIDES, 7, bh, ks[:, None], ds[None, :], H),
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        kvc = tl.load(
            KVC + _layout_offsets(STRIDES, 4, bh, ks[:, None], ds[None, :], H),
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        kvu = tl.load(
            KVU + _layout_offsets(STRIDES, 10, bh, ks[:, None], ds[None, :], H),
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        kcov = tl.load(
            KCOV + _layout_offsets(STRIDES, 13, bh, ks[:, None], ds[None, :], H),
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        vc = tl.load(
            VC + _layout_offsets(STRIDES, 2, bh, ks[:, None], ds[None, :], H),
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        vu = tl.load(
            VU + _layout_offsets(STRIDES, 8, bh, ks[:, None], ds[None, :], H),
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        vvc = tl.load(
            VVC + _layout_offsets(STRIDES, 5, bh, ks[:, None], ds[None, :], H),
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        vvu = tl.load(
            VVU + _layout_offsets(STRIDES, 11, bh, ks[:, None], ds[None, :], H),
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        vcov = tl.load(
            VCOV + _layout_offsets(STRIDES, 14, bh, ks[:, None], ds[None, :], H),
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        zc = tl.sum(kc * qc[None, :], axis=1) * scale
        zu = tl.sum(ku * qu[None, :], axis=1) * scale
        zvc = tl.sum(qvc[None, :] * kc * kc + qc[None, :] * qc[None, :] * kvc, axis=1) * scale2
        zvu = tl.sum(qvu[None, :] * ku * ku + qu[None, :] * qu[None, :] * kvu, axis=1) * scale2
        zcov = tl.sum(qcov[None, :] * kc * ku + qc[None, :] * qu[None, :] * kcov, axis=1) * scale2
        ac = tl.where(mask, tl.exp(zc - mc) / lc, 0.0)
        au = tl.where(mask, tl.exp(zu - mu) / lu, 0.0)
        avc = ac * ac * (cc + (1.0 - 2.0 * ac) * zvc)
        avu = au * au * (cu + (1.0 - 2.0 * au) * zvu)
        acov = ac * au * (ct + (1.0 - ac - au) * zcov)
        out_vc += tl.sum(ac[:, None] * ac[:, None] * vvc + avc[:, None] * vc * vc, axis=0)
        out_vu += tl.sum(au[:, None] * au[:, None] * vvu + avu[:, None] * vu * vu, axis=0)
        out_cov += tl.sum(ac[:, None] * au[:, None] * vcov + acov[:, None] * vc * vu, axis=0)

    tl.store(OVC + _layout_offsets(OUT_STRIDES, 0, bh, qi, ds, H), out_vc)
    tl.store(OVU + _layout_offsets(OUT_STRIDES, 1, bh, qi, ds, H), out_vu)
    tl.store(OCOV + _layout_offsets(OUT_STRIDES, 2, bh, qi, ds, H), out_cov)


def attention_variances(values, backend):
    """Compute per-head output moments without materializing the attention matrix."""
    values = tuple(value.contiguous() for value in values)
    qc, kc, vc, qvc, kvc, vvc, qu, ku, vu, qvu, kvu, vvu, qcov, kcov, vcov = values
    b, h, nq, d = qc.shape
    nk = kc.shape[2]
    rows = b * h * nq
    stats = torch.empty((rows, 7), device=qc.device, dtype=torch.float32)
    output = tuple(torch.empty(qc.shape, device=qc.device, dtype=torch.float32) for _ in range(3))
    strides = tuple(tensor.stride() for tensor in values)
    output_strides = tuple(tensor.stride() for tensor in output)
    if backend == "tiled_tf32x3":
        from .wan_attention_tiled import _row_stats_tiled, _value_moment_tiled

        grid = (triton.cdiv(nq, 16), b * h)
        meta = {
            "BM": 16,
            "BK": 32,
            "BD": max(16, d),
            "STRIDES": strides,
            "DOT_PRECISION": "tf32x3",
            "num_warps": 4,
            "num_stages": 1,
        }
        _row_stats_tiled[grid](
            qc, kc, qvc, kvc, qu, ku, qvu, kvu, qcov, kcov, stats, nq, nk, h, d, **meta
        )
        _value_moment_tiled[grid](
            qc,
            kc,
            vc,
            qvc,
            kvc,
            vvc,
            qu,
            ku,
            vu,
            qvu,
            kvu,
            vvu,
            qcov,
            kcov,
            vcov,
            stats,
            *output,
            nq,
            nk,
            h,
            d,
            OUT_STRIDES=output_strides,
            **meta,
        )
    else:
        _row_stats_kernel[(rows,)](
            qc,
            kc,
            qvc,
            kvc,
            qu,
            ku,
            qvu,
            kvu,
            qcov,
            kcov,
            stats,
            nq,
            nk,
            h,
            d,
            BLOCK_K=16,
            STRIDES=strides,
            num_warps=4,
        )
        _value_moment_kernel[(rows,)](
            qc,
            kc,
            vc,
            qvc,
            kvc,
            vvc,
            qu,
            ku,
            vu,
            qvu,
            kvu,
            vvu,
            qcov,
            kcov,
            vcov,
            stats,
            *output,
            nq,
            nk,
            h,
            d,
            BLOCK_K=16,
            STRIDES=strides,
            OUT_STRIDES=output_strides,
            num_warps=4,
        )
    cond_var, uncond_var = (_var(value) for value in output[:2])
    return cond_var, uncond_var, _cov(output[2], cond_var, uncond_var)
