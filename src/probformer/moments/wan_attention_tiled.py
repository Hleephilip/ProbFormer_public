"""Tiled, TF32x3 attention moment kernels for the optional tensor-core backend."""

import triton
import triton.language as tl


@triton.jit
def _offsets(STRIDES: tl.constexpr, INDEX: tl.constexpr, bh, position, ds, H: tl.constexpr):
    stride: tl.constexpr = STRIDES[INDEX]
    return (bh // H) * stride[0] + (bh % H) * stride[1] + position * stride[2] + ds * stride[3]


@triton.jit
def _row_stats_tiled(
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
    BM: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
    STRIDES: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    bh = tl.program_id(1)
    qs = tl.program_id(0) * BM + tl.arange(0, BM)
    ds = tl.arange(0, BD)
    qmask = (qs[:, None] < NQ) & (ds[None, :] < D)
    qc = tl.load(QC + _offsets(STRIDES, 0, bh, qs[:, None], ds[None, :], H), qmask, other=0).to(
        tl.float32
    )
    qu = tl.load(QU + _offsets(STRIDES, 6, bh, qs[:, None], ds[None, :], H), qmask, other=0).to(
        tl.float32
    )
    qvc = tl.load(QVC + _offsets(STRIDES, 3, bh, qs[:, None], ds[None, :], H), qmask, other=0).to(
        tl.float32
    )
    qvu = tl.load(QVU + _offsets(STRIDES, 9, bh, qs[:, None], ds[None, :], H), qmask, other=0).to(
        tl.float32
    )
    qcov = tl.load(QCOV + _offsets(STRIDES, 12, bh, qs[:, None], ds[None, :], H), qmask, other=0).to(
        tl.float32
    )
    scale = 1.0 / tl.sqrt(float(D))
    scale2 = scale * scale
    mc = tl.full((BM,), -float("inf"), tl.float32)
    mu = tl.full((BM,), -float("inf"), tl.float32)
    lc = tl.zeros((BM,), tl.float32)
    lu = tl.zeros((BM,), tl.float32)
    cc = tl.zeros((BM,), tl.float32)
    cu = tl.zeros((BM,), tl.float32)
    ct = tl.zeros((BM,), tl.float32)
    for start in range(0, NK, BK):
        ks = start + tl.arange(0, BK)
        kmask = (ks[None, :] < NK) & (ds[:, None] < D)
        kc = tl.load(KC + _offsets(STRIDES, 1, bh, ks[None, :], ds[:, None], H), kmask, other=0).to(
            tl.float32
        )
        ku = tl.load(KU + _offsets(STRIDES, 7, bh, ks[None, :], ds[:, None], H), kmask, other=0).to(
            tl.float32
        )
        kvc = tl.load(KVC + _offsets(STRIDES, 4, bh, ks[None, :], ds[:, None], H), kmask, other=0).to(
            tl.float32
        )
        kvu = tl.load(KVU + _offsets(STRIDES, 10, bh, ks[None, :], ds[:, None], H), kmask, other=0).to(
            tl.float32
        )
        kcov = tl.load(KCOV + _offsets(STRIDES, 13, bh, ks[None, :], ds[:, None], H), kmask, other=0).to(
            tl.float32
        )
        zc = tl.dot(qc, kc, input_precision=DOT_PRECISION) * scale
        zu = tl.dot(qu, ku, input_precision=DOT_PRECISION) * scale
        zvc = (
            tl.dot(qvc, kc * kc, input_precision=DOT_PRECISION)
            + tl.dot(qc * qc, kvc, input_precision=DOT_PRECISION)
        ) * scale2
        zvu = (
            tl.dot(qvu, ku * ku, input_precision=DOT_PRECISION)
            + tl.dot(qu * qu, kvu, input_precision=DOT_PRECISION)
        ) * scale2
        zcov = (
            tl.dot(qcov, kc * ku, input_precision=DOT_PRECISION)
            + tl.dot(qc * qu, kcov, input_precision=DOT_PRECISION)
        ) * scale2
        next_mc = tl.maximum(mc, tl.max(tl.where(ks[None, :] < NK, zc, -float("inf")), 1))
        next_mu = tl.maximum(mu, tl.max(tl.where(ks[None, :] < NK, zu, -float("inf")), 1))
        alpha_c, alpha_u = tl.exp(mc - next_mc), tl.exp(mu - next_mu)
        ec = tl.where(ks[None, :] < NK, tl.exp(zc - next_mc[:, None]), 0.0)
        eu = tl.where(ks[None, :] < NK, tl.exp(zu - next_mu[:, None]), 0.0)
        lc = lc * alpha_c + tl.sum(ec, 1)
        lu = lu * alpha_u + tl.sum(eu, 1)
        cc = cc * alpha_c * alpha_c + tl.sum(ec * ec * zvc, 1)
        cu = cu * alpha_u * alpha_u + tl.sum(eu * eu * zvu, 1)
        ct = ct * alpha_c * alpha_u + tl.sum(ec * eu * zcov, 1)
        mc, mu = next_mc, next_mu
    base = (bh * NQ + qs) * 7
    tl.store(STATS + base, mc, qs < NQ)
    tl.store(STATS + base + 1, mu, qs < NQ)
    tl.store(STATS + base + 2, lc, qs < NQ)
    tl.store(STATS + base + 3, lu, qs < NQ)
    tl.store(STATS + base + 4, cc / (lc * lc), qs < NQ)
    tl.store(STATS + base + 5, cu / (lu * lu), qs < NQ)
    tl.store(STATS + base + 6, ct / (lc * lu), qs < NQ)


@triton.jit
def _value_moment_tiled(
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
    BM: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
    STRIDES: tl.constexpr,
    OUT_STRIDES: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    bh = tl.program_id(1)
    qs = tl.program_id(0) * BM + tl.arange(0, BM)
    ds = tl.arange(0, BD)
    qmask = (qs[:, None] < NQ) & (ds[None, :] < D)
    qc = tl.load(QC + _offsets(STRIDES, 0, bh, qs[:, None], ds[None, :], H), qmask, other=0).to(
        tl.float32
    )
    qu = tl.load(QU + _offsets(STRIDES, 6, bh, qs[:, None], ds[None, :], H), qmask, other=0).to(
        tl.float32
    )
    qvc = tl.load(QVC + _offsets(STRIDES, 3, bh, qs[:, None], ds[None, :], H), qmask, other=0).to(
        tl.float32
    )
    qvu = tl.load(QVU + _offsets(STRIDES, 9, bh, qs[:, None], ds[None, :], H), qmask, other=0).to(
        tl.float32
    )
    qcov = tl.load(QCOV + _offsets(STRIDES, 12, bh, qs[:, None], ds[None, :], H), qmask, other=0).to(
        tl.float32
    )
    base = (bh * NQ + qs) * 7
    mc = tl.load(STATS + base, qs < NQ, other=0)
    mu = tl.load(STATS + base + 1, qs < NQ, other=0)
    lc = tl.load(STATS + base + 2, qs < NQ, other=1)
    lu = tl.load(STATS + base + 3, qs < NQ, other=1)
    cc = tl.load(STATS + base + 4, qs < NQ, other=0)
    cu = tl.load(STATS + base + 5, qs < NQ, other=0)
    ct = tl.load(STATS + base + 6, qs < NQ, other=0)
    scale = 1.0 / tl.sqrt(float(D))
    scale2 = scale * scale
    out_vc = tl.zeros((BM, BD), tl.float32)
    out_vu = tl.zeros((BM, BD), tl.float32)
    out_cov = tl.zeros((BM, BD), tl.float32)
    for start in range(0, NK, BK):
        ks = start + tl.arange(0, BK)
        kmask = (ks[None, :] < NK) & (ds[:, None] < D)
        kc = tl.load(KC + _offsets(STRIDES, 1, bh, ks[None, :], ds[:, None], H), kmask, other=0).to(
            tl.float32
        )
        ku = tl.load(KU + _offsets(STRIDES, 7, bh, ks[None, :], ds[:, None], H), kmask, other=0).to(
            tl.float32
        )
        kvc = tl.load(KVC + _offsets(STRIDES, 4, bh, ks[None, :], ds[:, None], H), kmask, other=0).to(
            tl.float32
        )
        kvu = tl.load(KVU + _offsets(STRIDES, 10, bh, ks[None, :], ds[:, None], H), kmask, other=0).to(
            tl.float32
        )
        kcov = tl.load(KCOV + _offsets(STRIDES, 13, bh, ks[None, :], ds[:, None], H), kmask, other=0).to(
            tl.float32
        )
        zc = tl.dot(qc, kc, input_precision=DOT_PRECISION) * scale
        zu = tl.dot(qu, ku, input_precision=DOT_PRECISION) * scale
        zvc = (
            tl.dot(qvc, kc * kc, input_precision=DOT_PRECISION)
            + tl.dot(qc * qc, kvc, input_precision=DOT_PRECISION)
        ) * scale2
        zvu = (
            tl.dot(qvu, ku * ku, input_precision=DOT_PRECISION)
            + tl.dot(qu * qu, kvu, input_precision=DOT_PRECISION)
        ) * scale2
        zcov = (
            tl.dot(qcov, kc * ku, input_precision=DOT_PRECISION)
            + tl.dot(qc * qu, kcov, input_precision=DOT_PRECISION)
        ) * scale2
        ac = tl.where(ks[None, :] < NK, tl.exp(zc - mc[:, None]) / lc[:, None], 0.0)
        au = tl.where(ks[None, :] < NK, tl.exp(zu - mu[:, None]) / lu[:, None], 0.0)
        avc = ac * ac * (cc[:, None] + (1.0 - 2.0 * ac) * zvc)
        avu = au * au * (cu[:, None] + (1.0 - 2.0 * au) * zvu)
        acov = ac * au * (ct[:, None] + (1.0 - ac - au) * zcov)
        vmask = (ks[:, None] < NK) & (ds[None, :] < D)
        vc = tl.load(VC + _offsets(STRIDES, 2, bh, ks[:, None], ds[None, :], H), vmask, other=0).to(
            tl.float32
        )
        vu = tl.load(VU + _offsets(STRIDES, 8, bh, ks[:, None], ds[None, :], H), vmask, other=0).to(
            tl.float32
        )
        vvc = tl.load(VVC + _offsets(STRIDES, 5, bh, ks[:, None], ds[None, :], H), vmask, other=0).to(
            tl.float32
        )
        vvu = tl.load(VVU + _offsets(STRIDES, 11, bh, ks[:, None], ds[None, :], H), vmask, other=0).to(
            tl.float32
        )
        vcov = tl.load(VCOV + _offsets(STRIDES, 14, bh, ks[:, None], ds[None, :], H), vmask, other=0).to(
            tl.float32
        )
        out_vc += tl.dot(ac * ac, vvc, input_precision=DOT_PRECISION) + tl.dot(
            avc, vc * vc, input_precision=DOT_PRECISION
        )
        out_vu += tl.dot(au * au, vvu, input_precision=DOT_PRECISION) + tl.dot(
            avu, vu * vu, input_precision=DOT_PRECISION
        )
        out_cov += tl.dot(ac * au, vcov, input_precision=DOT_PRECISION) + tl.dot(
            acov, vc * vu, input_precision=DOT_PRECISION
        )
    tl.store(OVC + _offsets(OUT_STRIDES, 0, bh, qs[:, None], ds[None, :], H), out_vc, qmask)
    tl.store(OVU + _offsets(OUT_STRIDES, 1, bh, qs[:, None], ds[None, :], H), out_vu, qmask)
    tl.store(OCOV + _offsets(OUT_STRIDES, 2, bh, qs[:, None], ds[None, :], H), out_cov, qmask)
