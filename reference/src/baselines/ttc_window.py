"""기준선 4: 판독 대조 `ttc_window` (연구설계 4장 비교군).

**이 모델은 적분하지 않는다 `[확실]`.** 업스트림 Poisson 입력 가중치
(`w_syn * f_poi` = 68.75 mV)가 발화 문턱(`v_th - v_0` = 7 mV)보다 훨씬 커서
입력 스파이크 하나가 그대로 출력 스파이크 하나를 만든다(중계). 측정: 입력 30개
→ 출력 29개, `gain`을 1에서 16으로 올려도 같다. 그래서 이 기준선이 재는 것은
"같은 1/TTC를 **창 판독**에 넣으면 어떻게 되는가"이며, 시간 적분의 기여가 아니다.
시간 적분 대조는 `src/baselines/ttc_integrator.py`가 맡는다 (결정 D22).

원래 의도(구조 vs 적분)와 달리, 이 모델은

- 입력: `ttc` 기준선과 **완전히 같은 1/TTC 한 줄** (같은 `VisualFeatures`),
- 변환: 경로 B와 **같은 꼴**의 포화 입력률 (음수 없음, 기저 발화, 상한),
- 중계: LIF 뉴런 하나 (업스트림 파라미터 그대로, 연결 없음) — 입력 1:1,
- 판정: 회로와 **같은 판독**(창 안의 발화 수 + 이력/불응기)

만 쓴다. 즉 `ttc` 기준선과 다른 것은 **판정 방식**(임계값 규칙 대신 창 판독)이다.

[모름] 1/TTC를 입력률로 바꾸는 반포화 상수와 시냅스 이득은 문헌값이 아니라
dev에서 고르는 공학적 값이며, 같은 예산(TUNING_BUDGET = 20)을 쓴다.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from brian2 import ms

from src.baselines import ttc
from src.circuit import adapted as ad
from src.circuit import params as cp
from src.encoder import input_mapping as im
from src.encoder.features import EncoderReport

NAME = "ttc_window"
NEURON_ID = "ttc_window_unit"

# 경로 B의 입력 규칙과 같은 상수 (`src/encoder/input_mapping.py: DEFAULT_MAPPING`).
MAPPING: dict[str, Any] = {
    "baseline_hz": float(im.DEFAULT_MAPPING["baseline_hz"]),
    "max_rate_hz": float(im.DEFAULT_MAPPING["max_rate_hz"]),
    "use_confidence": bool(im.DEFAULT_MAPPING["use_confidence"]),
}

# [확실] 이득은 결과를 바꾸지 않는다(중계이므로). 그래서 같은 예산 20개를 전부
# 반포화 상수에 쓴다. 이전 격자는 0.5-4.0이었고 고른 값이 경계(4.0)에 걸려 있었다
# (결정 D24), 그래서 위로 넓혔다. `gain`은 호환을 위해 남기고 1.0으로 고정한다.
CANDIDATES = [{"half_saturation": h, "gain": 1.0}
              for h in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0,
                        10.0, 12.0, 16.0, 20.0, 24.0, 32.0, 40.0, 48.0, 64.0, 80.0)]


def rate_series(report: EncoderReport, half_saturation: float) -> np.ndarray:
    """1/TTC -> 입력률 [Hz]. 경로 B와 같은 꼴: 기저 + (상한-기저) * x/(x+half) * 신뢰도."""
    signal = ttc.signal(report)
    x = np.maximum(np.nan_to_num(signal["inverse_ttc"], nan=0.0), 0.0)
    saturating = x / (x + float(half_saturation))
    confidence = (np.nan_to_num(report.array("expansion_confidence"), nan=0.0)
                  if MAPPING["use_confidence"] else np.ones(report.n_frames))
    baseline, ceiling = MAPPING["baseline_hz"], MAPPING["max_rate_hz"]
    return baseline + (ceiling - baseline) * saturating * confidence


def spike_times_ms(report: EncoderReport, params: Mapping[str, Any], *, seed: int) -> np.ndarray:
    """LIF 뉴런 하나의 발화 시각 [ms]. 연결은 없고 입력만 받는다."""
    rates = rate_series(report, float(params["half_saturation"]))
    plan = im.RatePlan(neuron_ids=[NEURON_ID], cell_types=["ttc_window"], sides=["not_applicable"],
                       rates_hz=rates[None, :], times_s=report.array("time_s"),
                       settings={"version": NAME})
    trains = im.rates_to_spike_trains(plan, clip_id=report.clip_id, seed=int(seed),
                                      fps=report.camera.fps)
    p = cp.upstream_params()
    weight = float(params["gain"]) * p["w_syn"] * p["f_poi"]
    simulation = ad.build_network(
        [NEURON_ID], edges=_no_edges(),
        drives=[ad.SpikeTrainDrive([NEURON_ID], [trains[NEURON_ID]], weight=weight)],
        rng_seed=int(seed),
    )
    duration_ms = 1000.0 * report.n_frames / report.camera.fps
    simulation.run(duration_ms * ms)
    return np.sort(simulation.spike_times_ms(NEURON_ID))


def _no_edges():
    import pandas as pd

    return pd.DataFrame({"pre_id": [], "post_id": [], "synapse_count": [], "sign": []})
