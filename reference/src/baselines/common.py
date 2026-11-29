"""기준선 공통 규약.

연구설계 4장: "H2 비교는 같은 인코더·같은 튜닝 예산·같은 행동 집합을 사용한다."
그래서 모든 기준선은
- 경로 B와 **같은 `VisualFeatures`**(`src/encoder/features.py`)만 본다,
- 같은 모양의 경보 규칙(임계값 + 연속 프레임 수)을 쓴다,
- 같은 수의 후보 설정(TUNING_BUDGET)으로 dev에서만 고른다.

OracleTruth는 보지 않는다. 학습형 기준선의 라벨은 `src/eval/`이 넘겨준다.
"""

from __future__ import annotations

import math

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from src.encoder.features import EncoderReport

# [추정] 모델마다 dev에서 평가할 후보 설정 수. 모든 모델에 같은 값을 쓴다.
TUNING_BUDGET = 20


@dataclass
class Decision:
    """한 클립의 경보. 경로 B의 `ClipResult.trigger_time_s`와 같은 자리."""

    clip_id: str
    trigger_time_s: float | None
    signal: np.ndarray
    threshold: float

    @property
    def triggered(self) -> bool:
        return self.trigger_time_s is not None


def frames_for_duration(duration_s: float, fps: float) -> int:
    """지속 시간(초)을 그 프레임률에서의 **프레임 수**로 바꾼다 (D51).

    프레임 수로 적힌 설정은 프레임률이 바뀌면 뜻이 달라진다. E0는 60 fps이고
    시뮬레이터 카메라는 최대 50 fps이므로(D54) 설정은 시간으로 적고 실행 시점의
    프레임률로 환산한다. **최소 1프레임**이다(0이면 지속 조건이 사라진다).
    """
    # 반올림은 **반올림 올림**(0.5는 위로)을 쓴다. 파이썬 기본 round는 짝수로 붙어
    # 2.5 -> 2가 되는데, 창은 요청한 시간보다 짧아지지 않는 쪽이 안전하다 `[확실]`.
    return max(1, math.floor(float(duration_s) * float(fps) + 0.5))


def trigger_from_signal(
    signal: np.ndarray,
    times_s: np.ndarray,
    threshold: float,
    min_frames: int = 2,
) -> float | None:
    """신호가 임계값을 `min_frames` 연속 넘은 첫 시각. 미래 프레임은 보지 않는다."""
    above = np.asarray(signal, dtype=float) > float(threshold)
    run = 0
    for i, flag in enumerate(above):
        run = run + 1 if flag else 0
        if run >= int(min_frames):
            return float(times_s[i])
    return None


def finite(values: np.ndarray, fill: float = 0.0) -> np.ndarray:
    out = np.asarray(values, dtype=float).copy()
    out[~np.isfinite(out)] = fill
    return out


def feature_matrix(report: EncoderReport) -> dict[str, np.ndarray]:
    """경로 B와 같은 특징을 기준선이 쓰기 좋은 형태로."""
    size = finite(report.array("angular_size_rad"))
    return {
        "time_s": report.array("time_s"),
        "angular_size_rad": size,
        "expansion_rate_rad_s": finite(report.array("expansion_rate_rad_s")),
        "angular_speed_rad_s": finite(report.array("angular_speed_rad_s")),
        "confidence": finite(report.array("confidence")),
        "detected": report.array("detected"),
    }
