"""영상 인코더: 프레임열에서 VisualFeatures를 뽑는다 (기술문서 3장).

입력 계약(3장 표)의 `VisualFeatures`는 "angles rad, angular_rate rad/s,
local motion"과 추정치·신뢰도다. 여기서는 원문이 말하는 첫 구현을 따른다:

    [추정·공통 인코더] 첫 구현은 단순 배경의 대비 물체를 분할·추적하고
    영상 크기와 중심, 변화율을 계산한다. (기술문서 3장)

인과성(T03)이 이 모듈의 핵심 제약이다. 프레임 i의 특징은 0..i 프레임만
사용한다. 미래 프레임을 보거나 전체 구간 정규화를 하지 않는다.

[모름] 복잡한 배경·가림·다중 물체는 다루지 않는다. 가정 위반은 features의
`flags`에 남기고 성능은 별도로 측정한다(기술문서 3장).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field
from typing import Any, Mapping, Sequence

import numpy as np

# cv2는 분할(연결 요소)에만 쓴다
import cv2

from src.encoder import ego as ego_mod

# 인코더 버전. 결과를 비교할 때 이 문자열로 구분한다.
#   e0_encoder_v1 - 2026-10-18 최초 (Step 5)
#   e0_encoder_v2 - 2026-10-18 가장자리에 걸친 프레임의 팽창률을 신뢰하지 않는다
ENCODER_VERSION = "e0_encoder_v2"
#: 시간 배경 모형을 쓰면 버전이 올라간다 (캐시·보고서가 섞이지 않게)
ENCODER_VERSION_TEMPORAL = "e0_encoder_v3"


#: 폐루프(로봇 머리 카메라) 입력 설정 (D109, 실측으로 고른 값).
#: 무공 검출률이 세 이동 상태 모두 **0.000**이 되고 공은 최초 1.7°에서 잡힌다.
CLOSED_LOOP_SETTINGS = {"background_model": "temporal", "temporal_window_s": 0.1}
#: 입력으로 쓰는 상단 행 수. 아래쪽은 **로봇 자기 팔다리**가 들어와 시간 배경으로도
#: 지워지지 않는다(정지 상태에서도 프레임 간 차이 최대 114 레벨).
CLOSED_LOOP_ROWS = 55


def crop_for_closed_loop(frames, rows: int | None = None):
    """폐루프 입력에서 쓰는 상단 영역만 남긴다 (D109)."""
    import numpy as np

    arr = np.asarray(frames)
    keep = int(rows or CLOSED_LOOP_ROWS)
    return arr[..., :keep, :] if arr.ndim >= 3 else arr[:keep]


def encoder_version(settings=None) -> str:
    """설정에 맞는 인코더 버전 문자열."""
    model = (settings or {}).get("background_model", "plane")
    return ENCODER_VERSION_TEMPORAL if model == "temporal" else ENCODER_VERSION


# --------------------------------------------------------------------------- #
# 계약 자료형 (기술문서 3장 표)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CameraIntrinsics:
    """CameraInfo의 K와 해상도."""

    width: int
    height: int
    fps: float
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_config(cls, section: Mapping[str, Any]) -> "CameraIntrinsics":
        return cls(
            width=int(section["width"]),
            height=int(section["height"]),
            fps=float(section["fps"]),
            fx=float(section["fx"]),
            fy=float(section["fy"]),
            cx=float(section["cx"]),
            cy=float(section["cy"]),
        )


@dataclass
class VisualFeatures:
    """프레임 한 장에서 추정한 값. 모두 현재·과거 프레임만으로 계산한다."""

    frame: int
    time_s: float
    detected: bool
    angular_size_rad: float          # 등가 원 지름의 각크기 추정
    expansion_rate_rad_s: float      # d(angular_size)/dt, 인과 차분
    azimuth_rad: float
    elevation_rad: float
    angular_speed_rad_s: float       # 중심의 영상 내 각속도 크기
    area_px: float
    contrast: float                  # 배경 대비 |잔차| 중앙값
    confidence: float                # 0..1 [추정]
    expansion_confidence: float = 0.0  # 팽창률에만 적용되는 신뢰도 [추정]
    ego_yaw_rate_rad_s: float = 0.0    # 이 프레임에서 뺀 카메라 회전 몫 (기술문서 3장)
    flags: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["flags"] = list(self.flags)
        return d


@dataclass
class EncoderReport:
    """클립 한 편의 인코딩 결과와 그 한계."""

    clip_id: str
    camera: CameraIntrinsics
    features: list[VisualFeatures]
    settings: dict[str, Any] = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return len(self.features)

    def detected_fraction(self) -> float:
        if not self.features:
            return float("nan")
        return sum(f.detected for f in self.features) / len(self.features)

    def array(self, name: str) -> np.ndarray:
        return np.asarray([getattr(f, name) for f in self.features], dtype=float)


DEFAULT_SETTINGS: dict[str, Any] = {
    # [추정] 아래 값은 전부 자극 집합을 보고 고른 공학적 기본값이며 문헌값이 아니다.
    "blur_px": 3,              # speckle(σ=0.03) 제거용 평활
    "contrast_threshold": 0.15,  # 배경 잔차가 이보다 크면 물체 후보. two_tone 단차 0.1보다 크게 둔다
    "min_area_px": 4.0,          # 이보다 작은 덩어리는 잡음으로 본다
    # [확실] D51: 프레임 수가 아니라 **시간**으로 적는다. 60 fps에서 3프레임 = 0.05 s이고,
    # 다른 프레임률에서는 `rate_window_for()`가 그 프레임률의 프레임 수로 바꾼다.
    "rate_window_s": 3 / 60.0,   # 인과 차분 창 (현재 포함 과거 구간)
    "plane_fit_iterations": 3,   # 배경 평면 로버스트 적합 반복
    # [확실] D107: 로봇 머리 카메라 입력에서는 평면 가정이 깨진다(바닥 질감·자기 음영).
    # "temporal"을 고르면 **최근 프레임의 중앙값**을 배경으로 쓴다. 합성 클립은 "plane"
    # 기본값을 그대로 쓰므로 E0 결과는 영향을 받지 않는다 (D108 기준 1).
    "background_model": "plane",   # "plane" | "temporal"
    "temporal_window_s": 0.2,      # 시간 배경 창 (D51: 프레임 수가 아니라 시간)
    "plane_fit_trim": 2.0,       # 잔차 표준편차 몇 배까지 배경으로 볼지
    # [확실] v2: 물체가 화면 가장자리에 걸린 프레임에서는 보이는 면적이 물체 크기가
    # 아니라 "프레임 안에 들어온 정도"를 따라 변한다. 그 프레임의 각크기를 팽창률
    # 추정에서 빼고 expansion_confidence를 0으로 둔다. 모든 모델에 같이 적용된다.
    "distrust_border_expansion": True,
    # [확실] 평활 때문에 잘린 물체의 경계가 화소 한두 칸 안쪽에서 끝난다. 여유를 두지
    # 않으면 "거의 잘린" 프레임이 신뢰 대상으로 남는다 (2026-10-18 확인).
    "border_margin_px": 2,
}


# --------------------------------------------------------------------------- #
# 분할
# --------------------------------------------------------------------------- #
def _to_gray(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    return arr.astype(np.float64) / 255.0


def background_residual(gray: np.ndarray, settings: Mapping[str, Any]) -> np.ndarray:
    """배경을 기울어진 평면으로 로버스트 적합하고 잔차를 돌려준다.

    [추정] uniform·gradient 배경은 평면으로 정확히 표현된다. two_tone의 단차
    (±0.1)는 평면으로 흡수되지 않지만 `contrast_threshold`(0.15)보다 작아서
    물체로 잡히지 않는다. 더 복잡한 배경은 이 가정 밖이다.
    """
    h, w = gray.shape
    ys, xs = np.mgrid[0:h, 0:w]
    design = np.stack([np.ones(h * w), xs.ravel() / w, ys.ravel() / h], axis=1)
    values = gray.ravel()
    keep = np.ones(values.shape, dtype=bool)
    residual = values - values.mean()
    for _ in range(int(settings["plane_fit_iterations"])):
        coef, *_ = np.linalg.lstsq(design[keep], values[keep], rcond=None)
        residual = values - design @ coef
        sigma = float(np.std(residual[keep])) or 1e-9
        keep = np.abs(residual) <= float(settings["plane_fit_trim"]) * sigma
        if keep.sum() < 16:
            break
    return residual.reshape(h, w)


def temporal_frames(settings: Mapping[str, Any], fps: float) -> int:
    """시간 배경 창의 프레임 수 (D51: 설정은 시간, 변환은 여기서)."""
    from src.baselines.common import frames_for_duration

    return max(2, frames_for_duration(float(settings.get("temporal_window_s", 0.2)),
                                      float(fps)))


def temporal_residual(frames: Sequence[np.ndarray], index: int,
                      settings: Mapping[str, Any], fps: float) -> np.ndarray:
    """**최근 프레임의 중앙값**을 배경으로 본 잔차 (인코더 v3, D107).

    프레임 i는 **0..i만** 쓴다(T03). 창이 아직 안 찼으면 평면 적합으로 되돌아간다.
    바닥 질감·자기 음영처럼 움직이지 않는 구조는 중앙값에 흡수되고, 빠르게 움직이는
    물체만 잔차로 남는다.
    """
    cfg = dict(DEFAULT_SETTINGS)
    cfg.update(settings or {})
    window = temporal_frames(cfg, fps)
    current = _to_gray(frames[index])
    if index + 1 < window:
        return background_residual(current, cfg)
    history = [_to_gray(frames[j]) for j in range(index - window + 1, index + 1)]
    background = np.median(np.stack(history), axis=0)
    return current - background


def segment(frame: np.ndarray, settings: Mapping[str, Any],
            residual: np.ndarray | None = None) -> dict[str, Any]:
    """프레임 한 장에서 가장 큰 대비 덩어리를 찾는다. 과거 프레임을 쓰지 않는다."""
    gray = _to_gray(frame)
    blur = int(settings["blur_px"])
    if blur >= 3 and blur % 2 == 1:
        gray = cv2.GaussianBlur(gray, (blur, blur), 0)

    if residual is None:
        residual = background_residual(gray, settings)
    else:
        # 밖에서 준 잔차(시간 배경 모형)에도 같은 평활을 적용한다
        if blur >= 3 and blur % 2 == 1:
            residual = cv2.GaussianBlur(residual.astype(np.float32), (blur, blur), 0)
    mask = (np.abs(residual) > float(settings["contrast_threshold"])).astype(np.uint8)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=4)

    best, best_area = 0, 0.0
    for label in range(1, n_labels):
        area = float(stats[label, cv2.CC_STAT_AREA])
        if area > best_area:
            best, best_area = label, area

    if best == 0 or best_area < float(settings["min_area_px"]):
        return {"detected": False, "area_px": 0.0, "centroid": (float("nan"), float("nan")),
                "contrast": float(np.abs(residual).max()), "touches_border": False,
                "bbox": None, "mask": np.zeros_like(mask, dtype=bool)}

    component = labels == best
    x, y = stats[best, cv2.CC_STAT_LEFT], stats[best, cv2.CC_STAT_TOP]
    bw, bh = stats[best, cv2.CC_STAT_WIDTH], stats[best, cv2.CC_STAT_HEIGHT]
    margin = int(settings.get("border_margin_px", 0))
    touches = bool(x <= margin or y <= margin
                   or x + bw >= mask.shape[1] - margin or y + bh >= mask.shape[0] - margin)
    return {
        "detected": True,
        "area_px": best_area,
        "centroid": (float(centroids[best][0]), float(centroids[best][1])),
        "contrast": float(np.median(np.abs(residual[component]))),
        "touches_border": touches,
        "bbox": (int(x), int(y), int(bw), int(bh)),
        "mask": component,
    }


# --------------------------------------------------------------------------- #
# 특징
# --------------------------------------------------------------------------- #
def _angles(cam: CameraIntrinsics, u: float, v: float) -> tuple[float, float]:
    return math.atan((u - cam.cx) / cam.fx), math.atan((v - cam.cy) / cam.fy)


def _angular_size(cam: CameraIntrinsics, area_px: float) -> float:
    """등가 원 반지름에서 각크기. [추정] 사각형·막대에는 근사다."""
    radius = math.sqrt(max(area_px, 0.0) / math.pi)
    return 2.0 * math.atan(radius / cam.fx)


def rate_window_for(settings: Mapping[str, Any], fps: float) -> int:
    """차분 창을 그 프레임률의 프레임 수로 (D51).

    옛 설정이 `rate_window_frames`를 직접 주면 그 값을 그대로 쓴다(과거 결과 재현용).
    차분에는 최소 두 점이 필요하므로 **2프레임 아래로는 내려가지 않는다**.
    """
    if settings.get("rate_window_frames") is not None:
        return int(settings["rate_window_frames"])
    from src.baselines.common import frames_for_duration

    return max(2, frames_for_duration(float(settings["rate_window_s"]), float(fps)))


def _causal_rate(values: Sequence[float], index: int, window: int, fps: float) -> float:
    """현재 프레임까지만 보고 기울기를 낸다. 값이 모자라면 0."""
    start = max(0, index - window + 1)
    xs, ys = [], []
    for i in range(start, index + 1):
        value = values[i]
        if value is None or not np.isfinite(value):
            continue
        xs.append(i / fps)
        ys.append(float(value))
    if len(xs) < 2:
        return 0.0
    slope = np.polyfit(np.asarray(xs), np.asarray(ys), 1)[0]
    return float(slope)


def encode_frames(
    frames: Sequence[np.ndarray] | np.ndarray,
    camera: CameraIntrinsics,
    *,
    clip_id: str = "unknown",
    settings: Mapping[str, Any] | None = None,
    ego_mode: str = "NONE",
    ego_packets: Sequence[Mapping[str, Any]] | None = None,
) -> EncoderReport:
    """프레임열 -> VisualFeatures 목록. 프레임 i는 0..i만 사용한다(T03).

    ego_mode는 기술문서 3장의 네 모드다(`src/encoder/ego.py`). 보정은 **요 회전만**
    다루고 방위 각속도에서 카메라 몫을 뺀다. 각크기·팽창률은 회전으로 변하지 않으므로
    건드리지 않는다 [추정].
    """
    cfg = dict(DEFAULT_SETTINGS)
    cfg.update(settings or {})
    frames = list(frames)
    ego_series = ego_mod.yaw_rate_series(
        list(ego_packets or []), ego_mode,
        [i / camera.fps for i in range(len(frames))], settings=cfg)
    ego_rates = ego_series["yaw_rate_rad_s"]
    ego_gated = ego_series["gated"]

    sizes: list[float] = []
    border_frames: list[bool] = []
    azimuths: list[float] = []
    elevations: list[float] = []
    out: list[VisualFeatures] = []

    use_temporal = cfg.get("background_model", "plane") == "temporal"
    for i, frame in enumerate(frames):
        residual = (temporal_residual(frames, i, cfg, camera.fps) if use_temporal else None)
        seg = segment(frame, cfg, residual)
        flags: list[str] = []
        if seg["detected"]:
            u, v = seg["centroid"]
            azimuth, elevation = _angles(camera, u, v)
            size = _angular_size(camera, seg["area_px"])
            if seg["touches_border"]:
                flags.append("touches_border")       # 잘린 물체 -> 크기 과소추정
        else:
            azimuth = elevation = float("nan")
            size = float("nan")
            flags.append("no_detection")
            if seg["contrast"] <= float(cfg["contrast_threshold"]):
                flags.append("low_contrast")

        sizes.append(size)
        azimuths.append(azimuth)
        elevations.append(elevation)
        border_frames.append(bool(seg["detected"] and seg["touches_border"]))

        window = rate_window_for(cfg, camera.fps)
        distrust = bool(cfg.get("distrust_border_expansion", False))
        # [확실] v2: 창 안에 가장자리에 걸린 프레임이 하나라도 있으면 그 구간의 면적 변화는
        # 물체 크기가 아니라 "프레임 안에 들어온 정도"를 따른다. 창 전체를 버린다.
        # 프레임 하나만 빼면 경계 프레임과 그 다음 프레임 사이의 도약이 오히려 더 큰
        # 기울기로 남는다 (2026-10-18 확인: 4.80 -> 7.85 rad/s).
        border_in_window = bool(distrust and any(border_frames[max(0, i - window + 1): i + 1]))
        expansion = 0.0 if border_in_window else _causal_rate(sizes, i, window, camera.fps)
        az_rate = _causal_rate(azimuths, i, window, camera.fps)
        el_rate = _causal_rate(elevations, i, window, camera.fps)
        # 회전 보정: 측정한 방위 각속도에서 카메라 몫만 뺀다 (기술문서 3장).
        az_rate = ego_mod.compensate_azimuth_rate(az_rate, float(ego_rates[i]))
        flags.extend(ego_series["flags"][i])
        speed = float(math.hypot(az_rate, el_rate))

        contrast = float(seg["contrast"])
        confidence = 0.0
        if seg["detected"]:
            # [추정] 대비 여유와 면적이 모두 충분할 때만 1에 가까워진다
            margin = min(1.0, contrast / max(2.0 * float(cfg["contrast_threshold"]), 1e-9))
            area_term = min(1.0, seg["area_px"] / (4.0 * float(cfg["min_area_px"])))
            confidence = float(margin * area_term * (0.5 if seg["touches_border"] else 1.0))
        expansion_confidence = 0.0 if border_in_window else confidence

        if bool(ego_gated[i]):
            # GATE_OFF(실패 기준선): 카메라가 도는 동안은 감지를 통째로 끈다.
            # v2(D29): 각크기와 검출까지 비워 **검출 실패와 같은 프레임**으로 만든다.
            # v1은 θ를 남겨, θ를 직접 쓰는 모델이 계속 발화했다.
            # 진짜 접근도 함께 사라지며, 그것이 이 기준선의 요점이다 (연구설계 4장).
            expansion = 0.0
            speed = 0.0
            confidence = 0.0
            expansion_confidence = 0.0
            size = float("nan")
            seg = {**seg, "detected": False, "area_px": 0.0}
            flags.append("ego_gated_off")

        out.append(
            VisualFeatures(
                frame=i,
                time_s=i / camera.fps,
                detected=bool(seg["detected"]),
                angular_size_rad=float(size) if np.isfinite(size) else float("nan"),
                expansion_rate_rad_s=expansion,
                azimuth_rad=float(azimuth) if np.isfinite(azimuth) else float("nan"),
                elevation_rad=float(elevation) if np.isfinite(elevation) else float("nan"),
                angular_speed_rad_s=speed,
                area_px=float(seg["area_px"]),
                contrast=contrast,
                confidence=confidence,
                expansion_confidence=expansion_confidence,
                ego_yaw_rate_rad_s=float(ego_rates[i]),
                flags=tuple(flags),
            )
        )

    return EncoderReport(clip_id=clip_id, camera=camera, features=out,
                         settings={**cfg, "ego_mode": ego_series["mode"],
                                   "version": encoder_version(cfg)})
