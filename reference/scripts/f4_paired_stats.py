"""D443 ⑤ - 짝지은 이진 결과(같은 공 · 두 조건)의 통계 보고 규칙 (순수 python, 시험 `tests/test_f4_paired_stats.py`).

규칙 (D443부터) `[확실]`:
- 검정: **정확 McNemar**(불일치 짝 b·c의 조건부 이항, 양측).
- 차이 구간: **Newcombe 혼합 점수 구간(1998, 방법 10)** - 짝 상관을 쓰는 Wilson 기반 구간.
- 백분위 부트스트랩 구간은 **쓰지 않는다**: 불일치 짝이 적을 때 포함 확률이 명목보다 낮다(아래 `coverage_sim`으로 확인).
"""
from __future__ import annotations

import math
import random


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def newcombe_paired_diff(both: int, only1: int, only2: int, neither: int, z: float = 1.959964) -> dict:
    """차이 p2 − p1 (p1 = 조건1 성공률 = (both+only1)/n, p2 = (both+only2)/n)의 Newcombe 방법 10 구간."""
    n = both + only1 + only2 + neither
    e, f, g, h = both, only1, only2, neither
    p1, p2 = (e + f) / n, (e + g) / n
    l1, u1 = wilson(e + f, n, z)
    l2, u2 = wilson(e + g, n, z)
    den = (e + f) * (g + h) * (e + g) * (f + h)
    if den == 0:
        phi = 0.0
    else:
        num = e * h - f * g
        num = max(num - n / 2, 0.0) if num > 0 else num
        phi = num / math.sqrt(den)
    d = p2 - p1
    delta = math.sqrt(max(0.0, (p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2))
    eps = math.sqrt(max(0.0, (u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2))
    return {"diff": d, "ci95": [max(-1.0, d - delta), min(1.0, d + eps)], "phi": phi}


def bootstrap_percentile(pairs: list[tuple[bool, bool]], reps: int = 4000, seed: int = 1) -> list[float]:
    rng = random.Random(seed)
    n = len(pairs)
    vals = []
    for _ in range(reps):
        s = [pairs[rng.randrange(n)] for _ in range(n)]
        vals.append((sum(b for _, b in s) - sum(a for a, _ in s)) / n)
    vals.sort()
    return [vals[int(0.025 * reps)], vals[int(0.975 * reps) - 1]]


def coverage_sim(p_both: float, p_only1: float, p_only2: float, n: int, sims: int = 400,
                 seed: int = 7, reps: int = 1000) -> dict:
    """참 차이 = p_only2 − p_only1. 두 구간의 실제 포함 확률과 McNemar 기각률(차이 0일 때 = 1종 오류)."""
    rng = random.Random(seed)
    true = p_only2 - p_only1
    hit_nc = hit_bs = rej = 0
    for s in range(sims):
        cells = [0, 0, 0, 0]
        pairs = []
        for _ in range(n):
            u = rng.random()
            k = 0 if u < p_both else 1 if u < p_both + p_only1 else 2 if u < p_both + p_only1 + p_only2 else 3
            cells[k] += 1
            pairs.append((k in (0, 1), k in (0, 2)))
        lo, hi = newcombe_paired_diff(*cells)["ci95"]
        hit_nc += lo <= true <= hi
        blo, bhi = bootstrap_percentile(pairs, reps=reps, seed=seed + s)
        hit_bs += blo <= true <= bhi
        rej += mcnemar_exact(cells[1], cells[2]) < 0.05
    return {"true_diff": true, "n": n, "sims": sims, "coverage_newcombe": hit_nc / sims,
            "coverage_bootstrap_percentile": hit_bs / sims, "mcnemar_reject_rate": rej / sims}


def _binom_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """정확 이항 구간 (이분법). 두 단측 정확 검정(각 α/2)의 반전이다."""
    if n == 0:
        return (0.0, 1.0)

    def solve(f, lo=0.0, hi=1.0):
        for _ in range(200):
            mid = (lo + hi) / 2
            if f(mid):
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2
    lo = 0.0 if k == 0 else solve(lambda p: 1 - _binom_cdf(k - 1, n, p) >= alpha / 2)
    hi = 1.0 if k == n else solve(lambda p: _binom_cdf(k, n, p) <= alpha / 2)
    return (lo, hi)


def paired_report(both: int, only1: int, only2: int, neither: int) -> dict:
    """D443 보고 규칙: 정확 McNemar p + 그것과 **같은 조건부 정확 구간**(불일치 중 조건2 몫 θ의 Clopper–Pearson,
    차이로 환산 = (b+c)/n · (2θ − 1)). 판정은 이 둘로만 한다. Newcombe는 보조로 함께 적는다."""
    n = both + only1 + only2 + neither
    m = only1 + only2
    theta = (only2 / m) if m else None
    lo, hi = clopper_pearson(only2, m) if m else (0.0, 1.0)
    return {"pairs": n, "both": both, "only1": only1, "only2": only2, "neither": neither,
            "diff_2_minus_1": (only2 - only1) / n,
            "mcnemar_exact_p": mcnemar_exact(only1, only2),
            "theta_only2_share": theta, "theta_ci95_exact": [lo, hi],
            "diff_ci95_conditional_exact": [m / n * (2 * lo - 1), m / n * (2 * hi - 1)],
            "newcombe_ci95_supplementary": newcombe_paired_diff(both, only1, only2, neither)["ci95"]}
