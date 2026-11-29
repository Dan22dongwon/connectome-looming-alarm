"""경로 B: 영상 -> 인코더 -> 입력 규칙 -> 회로 -> 경보 (기술문서 4장 의사코드).

    features = encoder(frame_history, ego_history)
    rates    = input_mapping(features, frozen_parameters)
    spikes   = circuit.advance(rates, until=simulation_time)
    trigger  = readout(spikes, hysteresis, refractory_window)

이 모듈은 **OracleTruth를 읽지 않는다**(CLAUDE.md 규칙 3). 정답 비교는
`src/eval/`에서만 한다. 경로 A(진단용 Poisson 주입)는 `src/circuit/diagnostics.py`
에 따로 있고 영상 성능으로 부르지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from brian2 import ms

from src.circuit import adapted as ad
from src.circuit.readout import ReadoutResult, readout
from src.encoder import input_mapping as im
from src.encoder.features import CameraIntrinsics, EncoderReport, encode_frames


@dataclass
class ClipResult:
    """한 클립의 경로 B 결과. 정답 정보는 들어 있지 않다."""

    clip_id: str
    duration_ms: float
    trigger_time_s: float | None
    gf_spike_times_ms: dict[str, np.ndarray]
    spike_times_by_type_ms: dict[str, np.ndarray]   # 세포 유형별로 모은 발화 시각 (시각화용)
    population_rates_hz: dict[str, float]
    cell_counts: dict[str, int]
    encoder: EncoderReport
    plan_summary: dict[str, Any]
    readout_result: ReadoutResult
    spike_counts: dict[str, int]
    build_report: dict[str, Any] = field(default_factory=dict)

    def detector_row(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "trigger_time_s": self.trigger_time_s,
            "triggered": self.trigger_time_s is not None,
            "gf_spikes": int(sum(len(v) for v in self.gf_spike_times_ms.values())),
            "lc4_rate_hz": self.population_rates_hz.get("LC4", float("nan")),
            "lplc2_rate_hz": self.population_rates_hz.get("LPLC2", float("nan")),
            "gf_rate_hz": self.population_rates_hz.get("DNp01", float("nan")),
            "detected_fraction": self.encoder.detected_fraction(),
            "input_mapping_version": self.plan_summary.get("version"),
        }


def run_clip(
    frames: np.ndarray,
    neurons: pd.DataFrame,
    edges: pd.DataFrame,
    camera: CameraIntrinsics,
    *,
    clip_id: str,
    seed: int,
    encoder_settings: Mapping[str, Any] | None = None,
    mapping_settings: Mapping[str, Any] | None = None,
    readout_settings: Mapping[str, Any] | None = None,
    dt_ms: float = 0.1,
    unknown_sign: str = "zero",
    interventions: Mapping[str, Sequence[str]] | None = None,
    readout_cell_type: str = "DNp01",
    record_states: bool = False,
) -> ClipResult:
    """한 클립을 끝까지 돌린다. 프레임 외의 입력은 없다."""
    report = encode_frames(frames, camera, clip_id=clip_id, settings=encoder_settings)
    rows = neurons[["neuron_id", "cell_type", "side"]].to_dict("records")
    plan = im.build_rate_plan(report, rows, mapping_settings)
    trains = im.rates_to_spike_trains(plan, clip_id=clip_id, seed=seed, fps=camera.fps)

    driven = [nid for nid in plan.neuron_ids if len(trains[nid])]
    drive = ad.SpikeTrainDrive(neuron_ids=driven, times_ms=[trains[nid] for nid in driven])

    sim = ad.network_from_graph(
        neurons,
        edges,
        dt=float(dt_ms) * ms,
        drives=[drive] if driven else [],
        unknown_sign=unknown_sign,
        interventions=interventions,
        record_states=record_states,
        rng_seed=seed,
    )
    duration_ms = 1000.0 * len(report.features) / camera.fps
    sim.run(duration_ms * ms)

    counts = sim.spike_counts()
    gf_ids = [str(n) for n in neurons.loc[neurons["cell_type"] == readout_cell_type, "neuron_id"]]
    gf_trains = {nid: sim.spike_times_ms(nid) for nid in gf_ids}
    all_gf = np.sort(np.concatenate([t for t in gf_trains.values()])) if gf_trains else np.array([])

    result = readout(all_gf, duration_ms, settings=readout_settings)
    seconds = duration_ms / 1000.0
    by_type: dict[str, float] = {}
    spikes_by_type: dict[str, np.ndarray] = {}
    cell_counts: dict[str, int] = {}
    for cell_type, group in neurons.groupby("cell_type"):
        ids = [str(n) for n in group["neuron_id"]]
        by_type[str(cell_type)] = float(np.mean([counts[i] for i in ids]) / seconds)
        cell_counts[str(cell_type)] = len(ids)
        trains = [sim.spike_times_ms(i) for i in ids]
        spikes_by_type[str(cell_type)] = np.sort(np.concatenate(trains)) if trains else np.array([])

    return ClipResult(
        clip_id=clip_id,
        duration_ms=duration_ms,
        trigger_time_s=None if result.trigger_time_ms is None else result.trigger_time_ms / 1000.0,
        gf_spike_times_ms=gf_trains,
        spike_times_by_type_ms=spikes_by_type,
        population_rates_hz=by_type,
        cell_counts=cell_counts,
        encoder=report,
        plan_summary=plan.summary(),
        readout_result=result,
        spike_counts=counts,
        build_report=sim.build_report,
    )
