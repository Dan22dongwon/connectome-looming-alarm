"""자기 움직임 보정 (기술문서 3장 "영상 입력과 자기 움직임 보정").

    [추정·보정] 카메라 회전은 시간 정렬된 IMU 또는 명령 기반 회전 예측으로
    보정할 수 있다. 병진 이동의 영상 보정은 깊이에 의존하므로 단안만으로
    완전하게 제거한다고 가정하지 않는다. 첫 H3 시험은 회전에 한정하고,
    병진 보정은 깊이 센서 사용 여부를 별도 요인으로 분리한다. (기술문서 3장)

그래서 여기서는 **요(yaw) 회전만** 보정한다. 병진·피치 보정은 하지 않으며,
자극 집합에도 그 둘은 없다.

    [추정·비교] NONE, IMU_ONLY, COMMAND_ONLY, FUSED 네 모드를 사용한다.
    IMU_ONLY와 FUSED가 같은 관측을 사용하도록 하고, 명령 사본의 추가 효과를
    분리한다. (기술문서 3장)

이 모듈은 외부 보정 모듈이다. 회로 안에서 보정하는 것이 아니므로 **공학적
보정**이며(기술문서 3장), 결과를 적을 때 그렇게 밝힌다.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

EGO_MODES = ("NONE", "IMU_ONLY", "COMMAND_ONLY", "FUSED", "GATE_OFF")

#: GATE_OFF는 보정이 아니라 **실패 기준선**이다.
#:
#:     [추정] 움직이는 동안 감지를 통째로 끄는 방식은 실제 위협도 놓칠 수 있어
#:     별도 실패 기준선으로만 다룬다. (연구설계 4장)
#:
#: 그래서 회전 중에는 보정 대신 감지를 끈다. 어느 모드도 이것을 "보정"으로 세지 않는다.
GATE_OFF = "GATE_OFF"

#: 게이트 **규칙** 버전 (결정 D29, D33).
#:   gate_off_v1 - 팽창률·각속도·신뢰도만 0으로 두고 각크기(θ)와 detected는 남겼다.
#:                 θ를 직접 쓰는 모델(learned)이 그대로 발화해 "통째로 끈다"가 아니었다.
#:   gate_off_v2 - 회전 중 프레임을 **검출 실패와 같게** 만든다: θ는 NaN, detected는 False.
#:   gate_off_v3 - v2와 같은 프레임에 **판정 단계 금지**를 더한다(S-1b): 게이트가
#:                 열려 있는 동안에는 어느 모델도 경보를 내지 못한다. 비운 특징은
#:                 "입력 없음"이 아니라 상수 입력이어서 v2에서도 경보가 남았다 `[확실]`.
#: 이전 결과는 `reports/step7_gate_off_v1/`과 `reports/step7_gate_off_v2/`에 보존한다.
GATE_OFF_VERSION = "gate_off_v3"

#: 게이트가 **특징**에 하는 일의 버전. v3는 v2와 같은 프레임을 만들므로(판정만 다르다)
#: 회로 발화 캐시는 갈라지지 않는다 `[확실]`. 캐시 꼬리표는 이 값을 쓴다.
GATE_OFF_FEATURE_VERSION = "gate_off_v2"

DEFAULT_EGO_SETTINGS: dict[str, Any] = {
    # [추정] FUSED는 IMU_ONLY와 같은 관측을 쓰고 명령 사본을 섞는다. 가중치는
    # 문헌값이 아니라 "둘을 같은 비중으로 본다"는 선택이며 설정으로 바꾼다.
    "fusion_command_weight": 0.5,
    # [추정] GATE_OFF가 감지를 끄는 회전 속도. IMU 잡음(1.5°/s)과 치우침(0.4°/s)
    # 위에 있고 자극의 회전 속도(45°/s)보다 한참 아래인 값을 골랐다.
    "gate_off_threshold_deg_s": 5.0,
}


def load_packets(path: Path | str) -> list[dict[str, Any]]:
    """클립 옆의 `*.ego.json`을 읽는다. 없으면 빈 목록."""
    path = Path(path)
    if not path.exists():
        return []
    return list(json.loads(path.read_text(encoding="utf-8")))


def _latest(packets: Sequence[Mapping[str, Any]], stamp: str, t_ns: int):
    """노출 시각 이전(또는 같은 시각)에 도착한 마지막 패킷.

    [확실] 기술문서 3장: "영상 지연 후 도착한 프레임에는 해당 노출 시각의 운동
    이력을 적용하며 현재 자세로 덮어쓰지 않는다." 그래서 뒤의 패킷은 보지 않는다.
    """
    chosen = None
    for packet in packets:
        if int(packet[stamp]) <= int(t_ns):
            chosen = packet
    return chosen


def yaw_rate_series(
    packets: Sequence[Mapping[str, Any]],
    mode: str,
    times_s: Sequence[float],
    *,
    settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """프레임 시각마다 보정에 쓸 카메라 요 회전 속도 [rad/s]와 그 한계."""
    mode = str(mode).upper()
    if mode not in EGO_MODES:
        raise ValueError(f"ego_mode={mode!r}는 기술문서 3장의 모드가 아니다: {EGO_MODES}")
    cfg = dict(DEFAULT_EGO_SETTINGS)
    cfg.update(settings or {})

    times = np.asarray(list(times_s), dtype=float)
    rates = np.zeros(len(times), dtype=float)
    gated = np.zeros(len(times), dtype=bool)
    flags: list[tuple[str, ...]] = [() for _ in times]
    if mode == "NONE":
        return {"mode": mode, "yaw_rate_rad_s": rates, "gated": gated, "flags": flags,
                "fusion_command_weight": float(cfg["fusion_command_weight"])}

    weight = float(cfg["fusion_command_weight"])
    gate_threshold = math.radians(float(cfg["gate_off_threshold_deg_s"]))
    for i, t in enumerate(times):
        t_ns = int(round(float(t) * 1e9))
        imu_packet = _latest(packets, "capture_ns", t_ns) if mode != "COMMAND_ONLY" else None
        command_packet = _latest(packets, "command_ns", t_ns) if mode != "IMU_ONLY" else None

        needed = [p for p, used in ((imu_packet, mode != "COMMAND_ONLY"),
                                    (command_packet, mode != "IMU_ONLY")) if used]
        if any(p is None for p in needed):
            # 규칙 5: 값이 없으면 0으로 꾸미지 않고 없다고 적는다.
            flags[i] = ("ego_missing",)
            continue
        if any(not bool(p["validity"]) for p in needed):
            flags[i] = ("ego_invalid",)
            continue

        imu = math.radians(float(imu_packet["imu_yaw_rate_deg_s"])) if imu_packet else 0.0
        command = (math.radians(float(command_packet["commanded_yaw_rate_deg_s"]))
                   if command_packet else 0.0)
        if mode == "IMU_ONLY":
            rates[i] = imu
        elif mode == "COMMAND_ONLY":
            rates[i] = command
        elif mode == "FUSED":
            rates[i] = (1.0 - weight) * imu + weight * command
        else:                                   # GATE_OFF: 보정하지 않고 감지를 끈다
            gated[i] = abs(imu) > gate_threshold

    return {"mode": mode, "yaw_rate_rad_s": rates, "gated": gated, "flags": flags,
            "fusion_command_weight": weight,
            "gate_off_threshold_rad_s": math.radians(float(cfg["gate_off_threshold_deg_s"]))}


def apparent_azimuth_rate(yaw_rate_rad_s: float) -> float:
    """카메라가 +방향으로 돌면 정지 물체는 영상에서 -방향으로 흐른다.

    부호 규약은 자극 생성기와 같다(`src/stimuli/generate.py`: 회전 클립에서
    `azimuth = azimuth - yaw_rate * t`).
    """
    return -float(yaw_rate_rad_s)


def compensate_azimuth_rate(measured_rate_rad_s: float, yaw_rate_rad_s: float) -> float:
    """측정한 방위 각속도에서 카메라 회전 몫만 뺀다."""
    return float(measured_rate_rad_s) - apparent_azimuth_rate(yaw_rate_rad_s)


def gated_frames(report: Any) -> np.ndarray:
    """인코더 보고에서 게이트가 열려 있던 프레임 (`ego_gated_off` 플래그).

    GATE_OFF v3의 판정 단계 금지는 이 배열만 보고 걸린다. 다른 모드에서는 플래그가
    없으므로 전부 False다.
    """
    return np.asarray([("ego_gated_off" in f.flags) for f in report.features], dtype=bool)
