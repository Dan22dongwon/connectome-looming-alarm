"""기준선 5: 적분 대조 `ttc_integrator` (연구설계 4장 비교군, 결정 D22).

커넥톰 경로 B가 낮은 오경보 구간에서 보인 우위가 **연결 구조** 때문인지, 아니면
**스파이크를 모아 문턱을 넘기는 시간 적분** 때문인지 가르기 위한 대조다.
`ttc_window`는 입력을 1:1로 중계해 이 질문에 답하지 못한다 `[확실]`.

이 모델은 커넥톰과 같은 조건을 맞추되 **구조만 없앤다**:

- 입력: `ttc` 기준선과 같은 1/TTC 한 줄. 모든 입력 세포가 **같은 신호**를 본다
  (커넥톰에서는 세포마다 LC4/LPLC2 특징이 다르다 - 그 차이가 "구조"다).
- 입력 집단: GF로 들어오는 실제 간선 집합과 **같은 수의 세포·간선·시냅스**
  (188간선 / 1,601시냅스). 가중치도 같은 규칙(`synapse_count * w_syn`)이다.
- 적분: 간선 하나는 문턱에 못 미친다(최대 16시냅스 = 4.4 mV < 7 mV). 평균 3개가
  모여야 발화한다 `[확실]`.
- 판정: 회로·`ttc_window`와 같은 창 판독.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from brian2 import mV, ms

from src.baselines import ttc_window
from src.circuit import adapted as ad
from src.circuit import params as cp
from src.encoder import input_mapping as im
from src.encoder.features import EncoderReport

NAME = "ttc_integrator"
OUTPUT_ID = "ttc_integrator_unit"

#: 입력 규칙은 `ttc_window`와 같은 꼴을 쓴다 (같은 1/TTC, 같은 포화식).
MAPPING = dict(ttc_window.MAPPING)

#: 예산 20개를 전부 반포화 상수에 쓴다 (`ttc_window`와 같은 격자).
CANDIDATES = [{"half_saturation": c["half_saturation"]} for c in ttc_window.CANDIDATES]


def synthetic_graph(edges: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    """GF 입력 간선을 그대로 베껴 출력 뉴런 하나로 모은다."""
    rows = []
    for index, edge in enumerate(edges.itertuples(index=False)):
        rows.append({
            "pre_id": f"{NAME}_in{index:04d}",
            "post_id": OUTPUT_ID,
            "synapse_count": float(edge.synapse_count),
            "sign": "excitatory",
            "sign_basis": "copied_from_connectome_edge_budget",
            "inclusion_reason": "integration_control",
        })
    graph = pd.DataFrame(rows)
    return [str(x) for x in graph["pre_id"]], graph


def peak_attenuation(params: Mapping[str, Any] | None = None) -> float:
    """시냅스 전압 `g` 한 번이 막전위 `v`에 남기는 최대 비율.

    `dv/dt = (v_0 - v + g)/t_mbr`, `dg/dt = -g/tau` 의 이중 지수 해에서
    최댓값을 그대로 계산한다. 업스트림 값(t_mbr 20 ms, tau 5 ms)에서 0.157이다
    `[확실]` - 즉 **g를 다 쓰지 못한다**. 이 감쇠를 빼고 세면 필요한 입력 수를
    6배 과소평가한다 (2026-10-18 확인).
    """
    p = dict(params or cp.upstream_params())
    t_mbr = float(p["t_mbr"] / ms)
    tau = float(p["tau"] / ms)
    if abs(t_mbr - tau) < 1e-12:                 # 같은 시정수면 t*tau/e 꼴
        return float(np.exp(-1.0))
    k = tau / (t_mbr - tau)
    t_peak = np.log(t_mbr / tau) * (t_mbr * tau / (t_mbr - tau))
    return float(k * (np.exp(-t_peak / t_mbr) - np.exp(-t_peak / tau)))


def inputs_to_threshold(graph: pd.DataFrame, params: Mapping[str, Any] | None = None) -> float:
    """평균 간선 기준으로 **동시에** 들어와야 하는 입력 수 (진단용).

    막전위 감쇠를 포함한다. 업스트림 파라미터와 이 그래프에서는 약 19개다 -
    LIF 하나는 긴 적분기가 아니라 **10 ms 규모의 동시성 검출기**에 가깝다 `[추정]`.
    """
    p = dict(params or cp.upstream_params())
    step_mv = float(graph["synapse_count"].mean()) * float(p["w_syn"] / mV)
    threshold_mv = float((p["v_th"] - p["v_0"]) / mV)
    return threshold_mv / (step_mv * peak_attenuation(p))


def simulate(trains: Mapping[str, np.ndarray], duration_ms: float,
             graph: pd.DataFrame, *, seed: int) -> np.ndarray:
    """입력 세포별 스파이크 시각을 주면 출력 뉴런의 발화 시각을 돌려준다."""
    neuron_ids = [str(x) for x in graph["pre_id"]] + [OUTPUT_ID]
    driven = [nid for nid in trains if len(trains[nid])]
    simulation = ad.build_network(
        neuron_ids, graph,
        drives=[ad.SpikeTrainDrive(driven, [np.asarray(trains[n], dtype=float) for n in driven])]
        if driven else [],
        rng_seed=int(seed),
    )
    simulation.run(float(duration_ms) * ms)
    return np.sort(simulation.spike_times_ms(OUTPUT_ID))


def _trains(report: EncoderReport, params: Mapping[str, Any], seed: int,
            inputs: Sequence[str]) -> dict[str, np.ndarray]:
    """입력 세포마다 같은 입력률, 각자의 Poisson 열 (커넥톰 입력과 같은 방식)."""
    rates = ttc_window.rate_series(report, float(params["half_saturation"]))
    plan = im.RatePlan(
        neuron_ids=list(inputs), cell_types=[NAME] * len(inputs),
        sides=["not_applicable"] * len(inputs),
        rates_hz=np.tile(rates, (len(inputs), 1)),
        times_s=report.array("time_s"), settings={"version": NAME},
    )
    return im.rates_to_spike_trains(plan, clip_id=report.clip_id, seed=int(seed),
                                    fps=report.camera.fps)


def input_spike_count(report: EncoderReport, params: Mapping[str, Any], *,
                      seed: int, edges: pd.DataFrame) -> int:
    inputs, _graph = synthetic_graph(edges)
    trains = _trains(report, params, seed, inputs)
    return int(sum(len(t) for t in trains.values()))


def spike_times_ms(report: EncoderReport, params: Mapping[str, Any], *,
                   seed: int, edges: pd.DataFrame) -> np.ndarray:
    inputs, graph = synthetic_graph(edges)
    trains = _trains(report, params, seed, inputs)
    duration_ms = 1000.0 * report.n_frames / report.camera.fps
    return simulate(trains, duration_ms, graph, seed=int(seed))
