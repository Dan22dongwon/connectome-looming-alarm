"""클립 위에 GF 발화와 경보를 겹쳐 그린 영상 (사람 확인용).

왼쪽은 탐지기가 본 그대로의 프레임, 오른쪽은 같은 시각의 회로 상태다.
- LC4 / LPLC2 집단 순간 발화율 막대 (최근 `window_ms` 창)
- GF(DNp01) 스파이크 래스터와 시간 커서
- 경보(readout) 시각부터 프레임에 ALERT 표시

[확실] 정답(OracleTruth)에서 온 표시는 oracle 라벨을 달아 구분한다. 이 영상은
`src/eval/`에서 만들며, 탐지기에는 어떤 정답도 들어가지 않는다.
[추정] 색·배치는 보기 편하려고 고른 값이며 결과에 영향을 주지 않는다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from src.circuit.pipeline import ClipResult

PANEL_W = 320
SCALE = 3
FONT = cv2.FONT_HERSHEY_SIMPLEX
COLOR_BG = (28, 28, 28)
COLOR_TEXT = (235, 235, 235)
COLOR_LC4 = (90, 180, 250)      # BGR
COLOR_LPLC2 = (120, 230, 140)
COLOR_GF = (80, 80, 255)
COLOR_ORACLE = (200, 200, 60)


def _window_rate_hz(spike_times_ms: np.ndarray, t_ms: float, window_ms: float, n_cells: int) -> float:
    if n_cells <= 0:
        return 0.0
    n = int(np.count_nonzero((spike_times_ms > t_ms - window_ms) & (spike_times_ms <= t_ms)))
    return n / (window_ms / 1000.0) / n_cells


def _bar(canvas: np.ndarray, x: int, y: int, w: int, h: int, value: float, vmax: float,
         color: tuple[int, int, int], label: str) -> None:
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (70, 70, 70), 1)
    filled = int(w * min(max(value / vmax, 0.0), 1.0)) if vmax > 0 else 0
    if filled > 0:
        cv2.rectangle(canvas, (x + 1, y + 1), (x + filled, y + h - 1), color, -1)
    cv2.putText(canvas, f"{label} {value:5.1f} Hz", (x, y - 5), FONT, 0.4, COLOR_TEXT, 1, cv2.LINE_AA)


def overlay_frames(
    frames: np.ndarray,
    result: ClipResult,
    spike_times_by_type: Mapping[str, np.ndarray],
    cell_counts: Mapping[str, int],
    *,
    window_ms: float = 20.0,
    oracle_collision_s: float | None = None,
    rate_max_hz: float = 120.0,
) -> list[np.ndarray]:
    """프레임마다 패널을 붙인 BGR 이미지 목록."""
    n_frames = frames.shape[0]
    fps = n_frames / (result.duration_ms / 1000.0)
    gf_all = np.sort(np.concatenate([t for t in result.gf_spike_times_ms.values()])) \
        if result.gf_spike_times_ms else np.array([])
    trigger_ms = None if result.trigger_time_s is None else result.trigger_time_s * 1000.0

    out: list[np.ndarray] = []
    for i in range(n_frames):
        t_ms = 1000.0 * i / fps
        frame = frames[i]
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        view = cv2.resize(np.ascontiguousarray(frame), (frame.shape[1] * SCALE, frame.shape[0] * SCALE),
                          interpolation=cv2.INTER_NEAREST)
        h = view.shape[0]
        panel = np.full((h, PANEL_W, 3), COLOR_BG, np.uint8)

        # --- 탐지기가 본 물체 ---
        feat = result.encoder.features[i]
        if feat.detected and np.isfinite(feat.azimuth_rad):
            cam = result.encoder.camera
            u = cam.cx + cam.fx * np.tan(feat.azimuth_rad)
            v = cam.cy + cam.fy * np.tan(feat.elevation_rad)
            r = cam.fx * np.tan(feat.angular_size_rad / 2.0)
            cv2.circle(view, (int(u * SCALE), int(v * SCALE)), max(int(r * SCALE), 2), (60, 220, 60), 1)

        cv2.putText(view, f"t={t_ms/1000:5.3f}s", (8, 20), FONT, 0.5, (40, 40, 40), 2, cv2.LINE_AA)
        cv2.putText(view, f"t={t_ms/1000:5.3f}s", (8, 20), FONT, 0.5, (250, 250, 250), 1, cv2.LINE_AA)
        if trigger_ms is not None and t_ms >= trigger_ms:
            cv2.rectangle(view, (2, 2), (view.shape[1] - 3, h - 3), COLOR_GF, 3)
            cv2.putText(view, "ALERT", (view.shape[1] - 95, 24), FONT, 0.6, (20, 20, 20), 4, cv2.LINE_AA)
            cv2.putText(view, "ALERT", (view.shape[1] - 95, 24), FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        # --- 패널: 집단 발화율 ---
        cv2.putText(panel, result.clip_id[:36], (10, 18), FONT, 0.38, COLOR_TEXT, 1, cv2.LINE_AA)
        y = 50
        for cell_type, color in (("LC4", COLOR_LC4), ("LPLC2", COLOR_LPLC2), ("DNp01", COLOR_GF)):
            rate = _window_rate_hz(np.asarray(spike_times_by_type.get(cell_type, [])), t_ms,
                                   window_ms, int(cell_counts.get(cell_type, 0)))
            _bar(panel, 12, y, PANEL_W - 24, 14, rate, rate_max_hz, color,
                 f"{cell_type} ({cell_counts.get(cell_type, 0)})")
            y += 44

        # --- 패널: GF 래스터 ---
        top, bottom = y + 10, h - 60
        left, right = 12, PANEL_W - 12
        cv2.rectangle(panel, (left, top), (right, bottom), (70, 70, 70), 1)
        cv2.putText(panel, "GF spikes", (left, top - 6), FONT, 0.4, COLOR_TEXT, 1, cv2.LINE_AA)
        span = max(result.duration_ms, 1.0)

        def x_of(t: float) -> int:
            return int(left + (right - left) * min(max(t / span, 0.0), 1.0))

        for k, (nid, train) in enumerate(sorted(result.gf_spike_times_ms.items())):
            row = top + 12 + k * 16
            if row > bottom - 6:
                break
            cv2.line(panel, (left, row), (right, row), (55, 55, 55), 1)
            for t in np.asarray(train):
                if t <= t_ms:                      # 미래 발화는 그리지 않는다
                    cv2.line(panel, (x_of(t), row - 6), (x_of(t), row + 6), COLOR_GF, 1)
            cv2.putText(panel, nid[-6:], (right - 46, row + 14), FONT, 0.3, (140, 140, 140), 1, cv2.LINE_AA)

        if oracle_collision_s is not None:
            xc = x_of(oracle_collision_s * 1000.0)
            cv2.line(panel, (xc, top), (xc, bottom), COLOR_ORACLE, 1)
            cv2.putText(panel, "collision (oracle)", (max(left, xc - 90), bottom + 14), FONT, 0.33,
                        COLOR_ORACLE, 1, cv2.LINE_AA)
        if trigger_ms is not None:
            xt = x_of(trigger_ms)
            cv2.line(panel, (xt, top), (xt, bottom), COLOR_GF, 1)
            cv2.putText(panel, f"trigger {trigger_ms/1000:.3f}s", (left, bottom + 30), FONT, 0.36,
                        COLOR_GF, 1, cv2.LINE_AA)
        cv2.line(panel, (x_of(t_ms), top), (x_of(t_ms), bottom), (230, 230, 230), 1)

        out.append(np.hstack([view, panel]))
    return out


def write_overlay_mp4(
    path: Path | str,
    images: Sequence[np.ndarray],
    playback_fps: float = 20.0,
) -> Path:
    """[추정] 기본 20 fps로 쓴다 (60 Hz 촬영을 3배 느리게 보는 셈)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = images[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(playback_fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter를 열 수 없다: {path}")
    for image in images:
        writer.write(image)
    writer.release()
    return path
