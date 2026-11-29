"""VisualFeatures -> 세포별 입력률 (기술문서 4장 "입력 규칙").

    [추정·입력 규칙] 특징값에서 세포별 입력률로의 변환은 별도 함수로 관리한다.
    입력률은 음수가 될 수 없고, 범위·포화·기저 발화·공간 매핑을 설정 파일에
    기록한다. 문헌의 LC4·LPLC2 반응식을 사용한다면 원문과 보충자료의 계수·
    단위·조건을 확인한 뒤 구현한다. 현재는 해당 적합 계수를 확정하지 않는다.
    (기술문서 4장)

그래서 이 모듈은 **문헌 적합 계수를 쓰지 않는다.** 아래 변환은 전부 `[추정]`
공학적 기본값이며 버전 문자열(`MAPPING_VERSION`)로 고정해 manifest에 남긴다.

세포 유형별 입력 특징 `[추정]`:
- LPLC2 <- 팽창률(d(angular_size)/dt)의 양수부. 연구설계 2장은 LPLC2의 looming
  선택성이 방사형 운동 관련 기전으로 설명돼 왔다고 적는다(인용 1-2).
- LC4   <- 중심의 영상 내 각속도 크기. 같은 문단이 LC4와 LPLC2가 GF에 주는
  정보의 "기능적 차이"를 전제한다. 어느 쪽도 반응식 계수가 아니다.

[모름] 반구 안의 수용야 위치는 현재 주석으로 확정할 수 없다(해부학적 좌표는
있으나 수용야 중심이 아니다). 따라서 공간 매핑은 좌/우 반구 수준까지만 둔다.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from src.encoder.features import EncoderReport, VisualFeatures

MAPPING_VERSION = "e0_feature_rate_v1"

DEFAULT_MAPPING: dict[str, Any] = {
    # [추정] 전부 공학적 기본값. 문헌 계수가 아니다.
    "version": MAPPING_VERSION,
    "baseline_hz": 2.0,            # 기저 발화 (기술문서 4장: 기저 발화를 설정에 기록)
    "max_rate_hz": 150.0,          # 포화 상한. 업스트림 r_poi(150 Hz)와 같은 자리
    "use_confidence": True,        # 인코더 신뢰도를 이득으로 곱한다
    "hemisphere_gate_floor": 0.25,  # 반대쪽 반구도 완전히 꺼지지는 않는다
    "hemisphere_gate_scale_rad": 0.17,  # 약 10도
    "cell_types": {
        "LPLC2": {"feature": "expansion_rate_rad_s", "half_saturation": 1.5, "rectify": True},
        "LC4": {"feature": "angular_speed_rad_s", "half_saturation": 1.0, "rectify": True},
    },
    "readout_cell_types": ["DNp01"],   # 외부 입력을 받지 않는다 (출력)
}


@dataclass
class RatePlan:
    """뉴런별 시간에 따른 입력률 (Hz). 행=뉴런, 열=프레임."""

    neuron_ids: list[str]
    cell_types: list[str]
    sides: list[str]
    rates_hz: np.ndarray          # (n_neurons, n_frames), 모두 >= 0
    times_s: np.ndarray
    settings: dict[str, Any]

    def summary(self) -> dict[str, Any]:
        return {
            "version": self.settings["version"],
            "n_neurons": len(self.neuron_ids),
            "n_frames": int(self.rates_hz.shape[1]),
            "min_hz": float(self.rates_hz.min()),
            "max_hz": float(self.rates_hz.max()),
            "mean_hz": float(self.rates_hz.mean()),
            "by_cell_type": {
                str(t): float(self.rates_hz[[i for i, c in enumerate(self.cell_types) if c == t]].mean())
                for t in sorted(set(self.cell_types))
            },
        }


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def hemisphere_gain(side: str, azimuth_rad: np.ndarray, settings: Mapping[str, Any]) -> np.ndarray:
    """[추정] 좌/우 반구 이득. 광축 왼쪽(azimuth<0)은 left 쪽을 더 민감하게 본다.

    [모름] 반구 안의 위치별 수용야는 확정하지 않았다. 같은 쪽 뉴런은 같은 이득을
    받는다. 좌/우가 아닌 side 값은 두 이득의 평균을 받는다.
    """
    floor = float(settings["hemisphere_gate_floor"])
    scale = float(settings["hemisphere_gate_scale_rad"])
    az = np.asarray(azimuth_rad, dtype=float)
    az = np.where(np.isfinite(az), az, 0.0)
    left = floor + (1.0 - floor) * _sigmoid(-az / scale)
    right = floor + (1.0 - floor) * _sigmoid(az / scale)
    key = str(side).lower()
    if key == "left":
        return left
    if key == "right":
        return right
    return 0.5 * (left + right)


def feature_series(report: EncoderReport, name: str, rectify: bool) -> np.ndarray:
    values = report.array(name)
    values = np.where(np.isfinite(values), values, 0.0)
    if rectify:
        values = np.maximum(values, 0.0)
    return values


def build_rate_plan(
    report: EncoderReport,
    neurons: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Any] | None = None,
) -> RatePlan:
    """인코더 결과 + 뉴런 목록 -> 뉴런별 입력률.

    `neurons`의 각 항목은 neuron_id, cell_type, side를 가진다
    (ch.2 `neurons.parquet`의 열 이름 그대로).
    """
    cfg: dict[str, Any] = {k: v for k, v in DEFAULT_MAPPING.items()}
    cfg.update(settings or {})
    cfg["cell_types"] = {**DEFAULT_MAPPING["cell_types"], **(cfg.get("cell_types") or {})}

    baseline = float(cfg["baseline_hz"])
    ceiling = float(cfg["max_rate_hz"])
    if baseline < 0 or ceiling < baseline:
        raise ValueError("baseline_hz >= 0 이고 max_rate_hz >= baseline_hz 여야 한다")

    azimuth = report.array("azimuth_rad")

    def _confidence(field: str) -> np.ndarray:
        if not bool(cfg["use_confidence"]):
            return np.ones(report.n_frames)
        values = report.array(field)
        return np.where(np.isfinite(values), values, 0.0)

    # 특징마다 신뢰도가 다르다: 팽창률은 인코더 v2에서 가장자리 프레임을 신뢰하지 않는다.
    # 규칙 자체는 바뀌지 않았고(= e0_feature_rate_v1), 어떤 신뢰도를 쓰는지는 인코더
    # 버전이 정한다. 두 버전을 결과에 함께 기록한다.
    confidence_general = _confidence("confidence")
    confidence_expansion = (_confidence("expansion_confidence")
                            if any(hasattr(f, "expansion_confidence") for f in report.features[:1])
                            else confidence_general)

    ids, types, sides, rows = [], [], [], []
    readout = {str(t) for t in cfg["readout_cell_types"]}
    for neuron in neurons:
        cell_type = str(neuron["cell_type"])
        rule = cfg["cell_types"].get(cell_type)
        ids.append(str(neuron["neuron_id"]))
        types.append(cell_type)
        sides.append(str(neuron.get("side", "unknown")))
        if rule is None or cell_type in readout:
            # 출력 뉴런과 규칙이 없는 유형은 외부 입력을 받지 않는다 (기저 발화도 없음)
            rows.append(np.zeros(report.n_frames))
            continue
        feature_name = str(rule["feature"])
        x = feature_series(report, feature_name, bool(rule.get("rectify", True)))
        half = float(rule["half_saturation"])
        saturating = x / (x + half)                      # 0..1, 음수 없음, 포화
        gain = hemisphere_gain(sides[-1], azimuth, cfg)
        confidence = (confidence_expansion if feature_name == "expansion_rate_rad_s"
                      else confidence_general)
        drive = saturating * gain * confidence
        rows.append(baseline + (ceiling - baseline) * drive)

    rates = np.vstack(rows) if rows else np.zeros((0, report.n_frames))
    if np.any(rates < 0):
        raise ValueError("입력률이 음수다 (기술문서 4장: 입력률은 음수가 될 수 없다)")
    return RatePlan(
        neuron_ids=ids,
        cell_types=types,
        sides=sides,
        rates_hz=rates,
        times_s=report.array("time_s"),
        settings=cfg,
    )


def _stream_seed(seed: int, clip_id: str, neuron_id: str) -> int:
    digest = hashlib.sha256(f"{seed}|{clip_id}|{neuron_id}|input_spikes".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def rates_to_spike_trains(
    plan: RatePlan,
    clip_id: str,
    seed: int,
    fps: float,
) -> dict[str, np.ndarray]:
    """비균질 Poisson 스파이크 시각(ms). 뉴런·클립마다 결정론적 난수열을 쓴다."""
    bin_s = 1.0 / float(fps)
    trains: dict[str, np.ndarray] = {}
    for row, neuron_id in enumerate(plan.neuron_ids):
        rng = np.random.default_rng(_stream_seed(seed, clip_id, neuron_id))
        times: list[float] = []
        for frame, rate in enumerate(plan.rates_hz[row]):
            if rate <= 0:
                continue
            count = rng.poisson(float(rate) * bin_s)
            if count:
                offsets = np.sort(rng.random(int(count))) * bin_s
                times.extend((frame * bin_s + offsets) * 1000.0)
        trains[neuron_id] = np.asarray(times, dtype=float)
    return trains
