"""P-3(외력 크기 파일럿, D55)의 방향·선택 규칙. 시뮬레이터를 불러오지 않는다."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

#: 승인된 세 방향 (D53). 물체가 **오는 쪽**의 방위각. 몸체 +x가 앞, +y가 왼쪽.
DIRECTIONS_DEG: tuple[float, ...] = (0.0, 25.0, -25.0)

#: [추정] 사각 펄스 길이 후보 (D38: 2~3개)
PULSE_S: tuple[float, ...] = (0.05, 0.10, 0.20)

#: 사전 등록한 목표 넘어짐 비율 구간 (`docs/e1_prestages.md`)
TARGET_BAND: tuple[float, float] = (0.35, 0.65)


def force_direction(bearing_deg: float) -> tuple[float, float]:
    """물체가 `bearing_deg`에서 올 때 로봇이 받는 힘의 방향(단위 벡터, 몸체 좌표).

    물체는 자기 쪽에서 로봇 쪽으로 움직이므로 충격은 **그 반대 방향**으로 작용한다.
    정면(0°)에서 오면 로봇은 뒤(−x)로 밀린다.
    """
    angle = math.radians(float(bearing_deg))
    return (-math.cos(angle), -math.sin(angle))


def pick_level(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """구간 안에서 **0.5에 가장 가까운** 수준을 고른다. 없으면 실패로 적는다."""
    low, high = TARGET_BAND
    in_band = [r for r in rows if low <= float(r["rate"]) <= high]
    if in_band:
        best = min(in_band, key=lambda r: abs(float(r["rate"]) - 0.5))
        return dict(best) | {"in_band": True}
    closest = min(rows, key=lambda r: abs(float(r["rate"]) - 0.5)) if rows else {}
    return dict(closest) | {
        "in_band": False,
        "note": ("[확실] 어떤 수준도 0.35~0.65에 들어오지 않았다. 격자를 옮겨 한 번 더 "
                 "훑어야 한다(천장·바닥 효과)."),
    }


def bracket(rows: Sequence[Mapping[str, Any]]) -> tuple[float, float] | None:
    """구간을 사이에 두고 걸치는 **인접 두 수준**. 세밀 격자를 여기에 깐다."""
    ordered = sorted(rows, key=lambda r: float(r["force_n"]))
    low, high = TARGET_BAND
    for a, b in zip(ordered, ordered[1:]):
        if float(a["rate"]) < low and float(b["rate"]) > high:
            return (float(a["force_n"]), float(b["force_n"]))
        if float(a["rate"]) <= high and float(b["rate"]) >= low and float(a["rate"]) < float(b["rate"]):
            if not (low <= float(a["rate"]) <= high) or not (low <= float(b["rate"]) <= high):
                return (float(a["force_n"]), float(b["force_n"]))
    return None
