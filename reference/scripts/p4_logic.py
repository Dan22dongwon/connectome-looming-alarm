"""P-4(상한 점검, D56)의 선택·판정 규칙. 시뮬레이터를 불러오지 않는다."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

#: D55에서 고정한 외력 (방위각 -> N), 전부 펄스 0.10 s
FORCE_N: dict[float, float] = {0.0: 1800.0, 25.0: 1900.0, -25.0: 1700.0}
PULSE_S = 0.10

#: USD에서 센 총 질량 (D35). Δv 해석용
ROBOT_MASS_KG = 32.239

#: 선행 타이밍 후보 (D56에서 실행 전에 고정)
LEADS_S: tuple[float, ...] = (0.1, 0.2, 0.4)

#: 시드 집합 - 선택(A)과 판정(B)은 겹치지 않는다 (D56)
SEED_A = 20261019
SEED_B = 20271101

#: 비김으로 보는 감소량 차이
TIE_EPS = 0.02


def delta_v(force_n: float, pulse_s: float = PULSE_S) -> float:
    """충격량 / 질량. 외력 세기를 속도 변화로 읽기 위한 값 (D56 ④)."""
    return float(force_n) * float(pulse_s) / ROBOT_MASS_KG


def select(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """세 방향 평균 감소량이 가장 큰 (후보, 타이밍). 비기면 오프셋 작은 쪽 → 선행 짧은 쪽."""
    best = max(float(r["reduction"]) for r in rows)
    tied = [r for r in rows if best - float(r["reduction"]) <= TIE_EPS]
    picked = min(tied, key=lambda r: (float(r["knee_rad"]), float(r["lead_s"])))
    return dict(picked) | {"best_reduction": best, "tie_broken": len(tied) > 1}


def _wilson(n_fell: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """이항 비율의 95 % 구간 (Wilson). 0이나 1에서도 폭이 생긴다."""
    if not n:
        return (float("nan"), float("nan"))
    p = n_fell / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def judge(without: tuple[int, int], with_prepare: tuple[int, int]) -> dict[str, Any]:
    """사전 등록 기준: **감소 + 95 % 구간 비중첩**. 판정은 시드 집합 B에서만 한다."""
    a_fell, a_n = without
    b_fell, b_n = with_prepare
    rate_a, rate_b = a_fell / a_n, b_fell / b_n
    ci_a, ci_b = _wilson(a_fell, a_n), _wilson(b_fell, b_n)
    overlap = not (ci_b[1] < ci_a[0] or ci_a[1] < ci_b[0])
    return {
        "n_without": a_n, "n_with": b_n,
        "fell_without": a_fell, "fell_with": b_fell,
        "rate_without": rate_a, "rate_with": rate_b,
        "ci95_without": [round(x, 3) for x in ci_a],
        "ci95_with": [round(x, 3) for x in ci_b],
        "reduction": rate_a - rate_b,
        "overlap": overlap,
        "passed": bool(rate_b < rate_a and not overlap),
    }
