"""D440 - 공(구)과 볼록 껍질 사이 거리 (numpy만, CPU 시험 `tests/test_d440_geometry.py`)."""
from __future__ import annotations

import numpy as np


def point_triangle_distance(p, a, b, c):
    """점 p (3,)와 삼각형 묶음 a,b,c (N,3) 사이 최소 거리들 (N,). Ericson 5.1.5 벡터화."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    vc_ = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    out = np.empty(len(a))
    closest = np.empty_like(a)
    done = np.zeros(len(a), bool)

    def setc(mask, val):
        m = mask & ~done
        closest[m] = val[m]
        done[m] = True
    setc((d1 <= 0) & (d2 <= 0), a)
    setc((d3 >= 0) & (d4 <= d3), b)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = d1 / (d1 - d3)
        setc((vc_ <= 0) & (d1 >= 0) & (d3 <= 0), a + v[:, None] * ab)
        setc((d6 >= 0) & (d5 <= d6), c)
        w = d2 / (d2 - d6)
        setc((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + w[:, None] * ac)
        w2 = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        setc((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + w2[:, None] * (c - b))
        denom = 1.0 / (va + vb + vc_)
        v3, w3 = vb * denom, vc_ * denom
        setc(np.ones(len(a), bool), a + ab * v3[:, None] + ac * w3[:, None])
    out[:] = np.linalg.norm(closest - p, axis=1)
    return out


def hull_distance(p, eq, tris_v, lower_bound_beyond: float | None = None):
    """볼록 껍질까지 거리. 안이면 음수(면까지 최대 부호거리). eq: (F,4) n·x + d ≤ 0 안쪽.

    기본은 **정확한** 거리다. `lower_bound_beyond`를 주면 면 거리 최댓값이 그보다 클 때 그 값(참 거리의
    하한)을 돌려 계산을 줄인다 - 피격 판정(거리 < 반지름)에는 하한이 반지름보다 크기만 하면 같은 답이다.
    """
    s = eq[:, :3] @ p + eq[:, 3]
    smax = float(s.max())
    if smax <= 0:
        return smax
    if lower_bound_beyond is not None and smax > lower_bound_beyond:
        return smax
    return float(point_triangle_distance(p, tris_v[:, 0], tris_v[:, 1], tris_v[:, 2]).min())
