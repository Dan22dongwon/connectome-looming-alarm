"""탐색 격자 경계 규칙 (결정 D24).

dev에서 고른 설정이 격자 **경계**에 있으면 더 좋은 값이 격자 밖일 수 있다. 규칙은
모든 모델에 같다:

1. 경계에 걸리면 **예산(20개)을 유지한 채** 그 방향으로 격자를 옮겨 재탐색한다.
2. 옮긴 격자에서 또 경계면 **같은 방향으로 한 번만 더** 옮긴다.
3. 그래도 경계면 더 옮기지 않고 **"경계 수렴 실패"**로 보고하고, 그 파라미터가
   성능에 거의 영향이 없는지(인접 후보 간 차이)를 함께 적는다.

[추정] 3단계에서 멈추는 이유: 경계가 계속 밀린다는 것은 그 파라미터가 단조롭게
작동하거나 거의 무관하다는 뜻이고, 무한정 넓히면 예산 비교가 깨진다.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

MAX_SHIFTS = 1          # 최초 이동 이후 추가로 허용하는 이동 횟수


def grid_levels(candidates: Sequence[Mapping[str, Any]]) -> dict[str, list]:
    """후보 목록에서 파라미터별 수준을 읽는다."""
    levels: dict[str, list] = defaultdict(list)
    for candidate in candidates:
        for key, value in candidate.items():
            if value not in levels[key]:
                levels[key].append(value)
    return {key: sorted(values) for key, values in levels.items()}


def edge_report(selected: Mapping[str, Any],
                candidates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """고른 값이 각 파라미터 격자의 끝에 있는지. 수준이 하나면 판정하지 않는다."""
    rows = []
    for key, values in grid_levels(candidates).items():
        if key not in selected or len(values) < 2:
            continue
        chosen = selected[key]
        at_edge = chosen in (values[0], values[-1])
        rows.append({
            "param": key,
            "selected": chosen,
            "range": [values[0], values[-1]],
            "n_levels": len(values),
            "at_edge": bool(at_edge),
            "edge": ("최솟값" if chosen == values[0] else "최댓값") if at_edge else None,
        })
    return rows


def shift_direction(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """경계에 걸린 파라미터마다 옮길 방향 ("down"=아래로, "up"=위로)."""
    return {row["param"]: ("down" if row["edge"] == "최솟값" else "up")
            for row in rows if row["at_edge"]}


def status(n_shifts: int, at_edge: bool) -> str:
    """규칙이 지금 무엇을 요구하는지."""
    if not at_edge:
        return "해결"
    return "격자 이동 필요" if int(n_shifts) <= MAX_SHIFTS - 1 else "경계 수렴 실패"


def neighbour_sensitivity(scores_by_level: Mapping[Any, float]) -> dict[str, Any]:
    """인접 수준 사이 성능 차이. 경계 수렴 실패를 보고할 때 함께 적는다."""
    levels = sorted(scores_by_level)
    values = [float(scores_by_level[level]) for level in levels]
    if len(levels) < 2:
        return {"levels": levels, "max_adjacent_delta": None, "span": None}
    deltas = [abs(b - a) for a, b in zip(values, values[1:])]
    return {
        "levels": levels,
        "max_adjacent_delta": max(deltas),
        "span": max(values) - min(values),
        "best_level": levels[values.index(max(values))],
    }
