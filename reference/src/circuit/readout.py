"""GF 발화 -> 경보 (기술문서 4장 의사코드의 `readout`).

    trigger = readout(spikes, hysteresis, refractory_window)

[추정] 창 안의 발화 수가 on 임계값 이상이면 경보를 켜고, off 임계값 아래로
내려가야 끈다(히스테리시스). 한 번 켜진 뒤 refractory_ms 동안은 다시 켜지지
않는다. 임계값은 문헌값이 아니라 설정값이며 동결 전까지 dev에서만 조정한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

DEFAULT_READOUT: dict[str, Any] = {
    "window_ms": 20.0,      # [추정] 미끄럼 창
    "on_spikes": 2,         # [추정] 창 안 발화 수가 이 이상이면 on
    "off_spikes": 1,        # [추정] 이 아래로 내려가면 off
    "refractory_ms": 100.0,  # [추정] 재발동 금지 구간
}


@dataclass
class ReadoutResult:
    trigger_time_ms: float | None
    trigger_times_ms: list[float]
    on_intervals_ms: list[tuple[float, float]]
    counts: np.ndarray                  # 창 안 발화 수 (스텝마다)
    times_ms: np.ndarray
    settings: dict[str, Any] = field(default_factory=dict)

    @property
    def triggered(self) -> bool:
        return self.trigger_time_ms is not None


def readout(
    spike_times_ms: Sequence[float] | np.ndarray,
    duration_ms: float,
    step_ms: float = 1.0,
    settings: Mapping[str, Any] | None = None,
) -> ReadoutResult:
    """GF 스파이크 시각에서 경보 시각을 낸다. 미래 발화는 보지 않는다."""
    cfg = dict(DEFAULT_READOUT)
    cfg.update(settings or {})
    on_count = int(cfg["on_spikes"])
    off_count = int(cfg["off_spikes"])
    if off_count > on_count:
        raise ValueError("off_spikes는 on_spikes보다 클 수 없다 (히스테리시스)")

    spikes = np.sort(np.asarray(spike_times_ms, dtype=float))
    times = np.arange(0.0, float(duration_ms) + 1e-9, float(step_ms))
    window = float(cfg["window_ms"])
    counts = np.zeros(times.shape, dtype=int)
    for i, t in enumerate(times):
        counts[i] = int(np.count_nonzero((spikes > t - window) & (spikes <= t)))

    refractory = float(cfg["refractory_ms"])
    on = False
    last_on = -np.inf
    triggers: list[float] = []
    intervals: list[tuple[float, float]] = []
    start = 0.0
    for t, c in zip(times, counts):
        if not on and c >= on_count and (t - last_on) >= refractory:
            on, start, last_on = True, float(t), float(t)
            triggers.append(float(t))
        elif on and c <= off_count:
            on = False
            intervals.append((start, float(t)))
    if on:
        intervals.append((start, float(times[-1])))

    return ReadoutResult(
        trigger_time_ms=triggers[0] if triggers else None,
        trigger_times_ms=triggers,
        on_intervals_ms=intervals,
        counts=counts,
        times_ms=times,
        settings=cfg,
    )
