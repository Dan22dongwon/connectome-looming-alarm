"""머리 카메라 보정(D52)과 시야 확인(D53). 화면 없이 프레임만 뽑아 잰다.

- 카메라를 `head_link`에 달고 **고정 피치 보정**을 준다(동적 안정화 없음).
- 보정값별로 한 프레임을 저장하고 **지평선 행 위치**를 영상에서 직접 잰다.
- FOV는 설정값(초점·조리개)에서 계산한다.
- D53의 세 방향(정면, 좌전 45°, 우전 45°)에 **표식 구**를 놓아 화면에 들어오는지 본다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/p1_camera_check.py --pitch_deg 22.4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

OUT_DIR = PROJECT_ROOT / "reports" / "camera_check"
WIDTH, HEIGHT = 640, 480
FOCAL_MM, APERTURE_MM = 15.0, 20.955
MARKER_DIRECTIONS_DEG = (0.0, 45.0, -45.0)      # 정면, 좌전, 우전 (D53)
MARKER_RANGE_M = 3.0
MARKER_RADIUS_M = 0.15


def fov_deg(width: int = WIDTH, height: int = HEIGHT) -> dict:
    """핀홀 카메라의 가로·세로 화각. 세로 조리개는 가로 × (높이/너비)다."""
    horizontal = 2 * math.degrees(math.atan(APERTURE_MM / (2 * FOCAL_MM)))
    vertical_aperture = APERTURE_MM * height / width
    vertical = 2 * math.degrees(math.atan(vertical_aperture / (2 * FOCAL_MM)))
    return {"horizontal_deg": horizontal, "vertical_deg": vertical,
            "half_vertical_deg": vertical / 2, "half_horizontal_deg": horizontal / 2}


def horizon_fraction(pitch_down_deg: float, half_vertical_deg: float) -> float | None:
    """광축이 `pitch_down_deg`만큼 아래를 볼 때 지평선이 화면 어디에 오는가.

    0 = 화면 중앙, 1 = 위쪽 끝. 1보다 크면 화면 밖이다.
    """
    if abs(pitch_down_deg) >= 90:
        return None
    return math.tan(math.radians(pitch_down_deg)) / math.tan(math.radians(half_vertical_deg))


def measure_horizon_row(rgb) -> dict:
    """영상에서 하늘/바닥 경계 행을 찾는다 (하늘은 파랗고 바닥은 회색 체커보드)."""
    import numpy as np

    image = np.asarray(rgb, dtype=float)
    blue_excess = image[..., 2] - image[..., :2].mean(axis=-1)   # 파랑 우세도
    per_row = blue_excess.mean(axis=1)
    sky = per_row > (per_row.min() + per_row.max()) / 2.0
    rows = np.flatnonzero(sky)
    if not len(rows):
        return {"horizon_row": None, "sky_fraction": 0.0, "note": "하늘이 보이지 않는다"}
    last_sky = int(rows.max())
    height = image.shape[0]
    return {"horizon_row": last_sky, "image_height": height,
            "sky_fraction": float(len(rows)) / height,
            "horizon_from_centre": float((height / 2 - last_sky) / (height / 2)),
            "note": "[확실] 파랑 우세도로 하늘/바닥을 가른 행"}
