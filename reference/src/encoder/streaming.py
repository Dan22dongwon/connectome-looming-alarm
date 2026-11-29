"""프레임을 **한 장씩** 넣어 쓰는 인코더 (폐루프용, D160·D154 조건 4).

왜 필요한가 `[확실]`: `encode_frames`는 클립 전체를 받아 매번 처음부터 다시 센다.
폐루프에서는 정책 스텝마다 **새 프레임 한 장**만 생기므로, 클립 단위 호출을 반복하면
같은 프레임을 창 길이만큼 거듭 계산한다(프레임당 0.349 ms × 창 10프레임 = 10배).

이 클래스는 `encode_frames`와 **같은 함수들**(`segment`·`temporal_residual`·
`_causal_rate`)을 그대로 불러 쓰고, 창에 필요한 만큼의 과거만 들고 있는다. 그래서
결과는 `encode_frames`의 같은 프레임과 **같아야 한다** - 시험이 그것을 고정한다.

한계 `[확실]`:
- 자기운동 보정(ego)은 `NONE`만 지원한다. 폐루프 캡처도 ego 패킷 없이 돌렸다(D96).
- 기울기 창은 **shift 불변**이라 과거를 잘라도 같은 값이 나온다(polyfit의 성질).
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Mapping

import numpy as np

from src.encoder import features as fe


class StreamingEncoder:
    """프레임 한 장 → `VisualFeatures` 한 개. 과거는 창 길이만큼만 들고 있는다."""

    def __init__(self, camera: fe.CameraIntrinsics,
                 settings: Mapping[str, Any] | None = None) -> None:
        cfg = dict(fe.DEFAULT_SETTINGS)
        cfg.update(settings or {})
        self.camera = camera
        self.settings = cfg
        self.rate_window = fe.rate_window_for(cfg, camera.fps)
        self.temporal_window = (fe.temporal_frames(cfg, camera.fps)
                                if cfg.get("background_model") == "temporal" else 1)
        keep = max(self.rate_window, self.temporal_window) + 1
        self._frames: deque = deque(maxlen=keep)
        self._sizes: deque = deque(maxlen=keep)
        self._azimuths: deque = deque(maxlen=keep)
        self._elevations: deque = deque(maxlen=keep)
        self._border: deque = deque(maxlen=keep)
        self.index = -1              # 지금까지 넣은 **절대** 프레임 번호

    def reset(self) -> None:
        """에피소드 경계: 과거를 버린다 (프레임 번호도 0부터 다시)."""
        for buffer in (self._frames, self._sizes, self._azimuths, self._elevations,
                       self._border):
            buffer.clear()
        self.index = -1

    def push(self, frame) -> fe.VisualFeatures:
        """프레임 한 장을 넣고 그 프레임의 특징을 돌려준다."""
        cfg = self.settings
        self.index += 1
        self._frames.append(np.asarray(frame))
        use_temporal = cfg.get("background_model", "plane") == "temporal"
        if use_temporal:
            if self.index + 1 < self.temporal_window:
                # 창이 아직 안 찼다 - `temporal_residual`과 같은 되돌림(평면 적합)
                residual = fe.background_residual(fe._to_gray(self._frames[-1]), cfg)
            else:
                residual = fe.temporal_residual(list(self._frames),
                                                len(self._frames) - 1, cfg,
                                                self.camera.fps)
        else:
            residual = None
        seg = fe.segment(self._frames[-1], cfg, residual)
        flags: list[str] = []
        if seg["detected"]:
            u, v = seg["centroid"]
            azimuth, elevation = fe._angles(self.camera, u, v)
            size = fe._angular_size(self.camera, seg["area_px"])
            if seg["touches_border"]:
                flags.append("touches_border")
        else:
            azimuth = elevation = size = float("nan")
            flags.append("no_detection")
            if seg["contrast"] <= float(cfg["contrast_threshold"]):
                flags.append("low_contrast")
        self._sizes.append(size)
        self._azimuths.append(azimuth)
        self._elevations.append(elevation)
        self._border.append(bool(seg["detected"] and seg["touches_border"]))

        last = len(self._sizes) - 1
        window = self.rate_window
        distrust = bool(cfg.get("distrust_border_expansion", False))
        border_in_window = bool(distrust and any(
            list(self._border)[max(0, last - window + 1): last + 1]))
        expansion = (0.0 if border_in_window
                     else fe._causal_rate(list(self._sizes), last, window, self.camera.fps))
        az_rate = fe._causal_rate(list(self._azimuths), last, window, self.camera.fps)
        el_rate = fe._causal_rate(list(self._elevations), last, window, self.camera.fps)
        speed = float(math.hypot(az_rate, el_rate))

        contrast = float(seg["contrast"])
        confidence = 0.0
        if seg["detected"]:
            margin = min(1.0, contrast / max(2.0 * float(cfg["contrast_threshold"]), 1e-9))
            area_term = min(1.0, seg["area_px"] / (4.0 * float(cfg["min_area_px"])))
            confidence = float(margin * area_term * (0.5 if seg["touches_border"] else 1.0))
        expansion_confidence = 0.0 if border_in_window else confidence
        return fe.VisualFeatures(
            frame=self.index, time_s=self.index / self.camera.fps,
            detected=bool(seg["detected"]),
            angular_size_rad=float(size) if np.isfinite(size) else float("nan"),
            expansion_rate_rad_s=expansion,
            azimuth_rad=float(azimuth) if np.isfinite(azimuth) else float("nan"),
            elevation_rad=float(elevation) if np.isfinite(elevation) else float("nan"),
            angular_speed_rad_s=speed, area_px=float(seg["area_px"]),
            contrast=contrast, confidence=confidence,
            expansion_confidence=expansion_confidence,
            ego_yaw_rate_rad_s=0.0, flags=tuple(flags))


def frame_rates(feature: fe.VisualFeatures, neurons, settings: Mapping[str, Any] | None = None,
                ) -> np.ndarray:
    """특징 한 프레임 → 뉴런별 입력률 (`build_rate_plan`과 **같은 규칙**).

    `build_rate_plan`은 클립 전체를 받으므로 프레임 하나만 담은 보고를 만들어 넘긴다 -
    규칙을 베껴 쓰지 않는다(베끼면 두 길이 조용히 갈라진다).
    """
    from src.encoder import input_mapping as im

    report = fe.EncoderReport(clip_id="online", camera=_DUMMY_CAMERA,
                              features=[feature], settings=dict(settings or {}))
    plan = im.build_rate_plan(report, neurons, settings)
    return np.asarray(plan.rates_hz[:, 0], dtype=float)


_DUMMY_CAMERA = fe.CameraIntrinsics(width=1, height=1, fx=1.0, fy=1.0, cx=0.0, cy=0.0,
                                    fps=50.0)
