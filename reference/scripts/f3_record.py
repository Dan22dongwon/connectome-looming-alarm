"""폐루프 장면 녹화 — **예시 영상**이고 통계가 아니다 (D179, 선택 규칙은 평가 전 커밋).

무엇을 담는가 (사용자 지시 2026-10-22):

1. 같은 공 조건에서 감지기를 바꿔 **나란히** 볼 수 있게, 장면 이름에 감지기·칸을 적는다
2. 로봇 시점 화면에 **머리 카메라 원본** + **인코더가 실제로 보는 영역(상단 55행)** +
   검출 덩어리 + 경보 점수·래치 + 판독 방향 + 행동을 적고, **3인칭과 시간 동기**로 둔다
   (같은 프레임에 나란히 그리므로 동기는 구성상 보장된다)
3. **헛경보 장면**: 공 없는 에피소드에서 경보가 켜진 에피소드
4. 장면 선택은 **녹화 전용 난수 흐름**(`seed + SCENE_SEED_OFFSET`)에서 각 칸의
   **앞 두 개**다. 규칙은 평가 전에 커밋하고 목록을 문서에 남긴다

칸(cell)의 정의: 공 있는 에피소드는 `감지기 × 피함/맞음 × 방위(−/정면/+)`, 공 없는
에피소드는 `감지기 × 헛경보`다. 정면 띠는 `f3_bearing_sides`와 **같은 ±5°**다.

왜 덩어리 위치를 각도에서 그리는가 `[확실: 계산]`: 작업자가 돌려주는 진단값은
덩어리의 **방위각·각크기**다(D176, 화소 좌표가 아니다). 머리 카메라는 핀홀이고
초점 15 mm · 가로 조리개 20 mm · 폭 160화소이므로 초점거리는 `160 × 15/20 = 120`
화소다 → `x = 80 + 120 · tan(방위각)`, 반지름 `= 120 · tan(각크기/2)`. 이 변환은
근사가 아니라 그 카메라 모형의 정의다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: 녹화 전용 난수 흐름 (평가·검증과 겹치지 않는다, D179)
SCENE_SEED_OFFSET = 20_000
#: 칸마다 남기는 장면 수
PER_CELL = 2
#: 정면 띠 - `scripts/f3_bearing_sides.py`와 같은 값
FRONTAL_DEG = 5.0
#: 영상이 가는 곳 (git 제외)
VIDEO_DIR = PROJECT_ROOT / "reports" / "video" / "f3"
#: 머리 카메라의 화소 초점거리 = 폭 × 초점/조리개 (`cl.head_camera_cfg`)
FOCAL_PX = 160.0 * 15.0 / 20.0
#: 걷는 중으로 보는 이동 상태 (그 밖은 정지로 본다)
MOVING_STATES = ("slow", "fast", "walk", "walking")
#: 한글 글꼴 후보 - 없으면 라틴 글자로 떨어진다(그림이 비지 않게)
FONT_CANDIDATES = ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                   "/usr/share/fonts/truetype/nanum/NanumGothic.ttf")


def run_video_dir(base, *, run_id: str | None = None, now: float | None = None):
    """**실행마다 다른** 녹화 폴더 (D228 승인 → D230).

    왜 `[확실]`: 예전에는 모든 실행이 `reports/video/f3`에 **같은 파일 이름**으로 썼다.
    그래서 2026-10-26의 학습된 정책 녹화가 2026-10-22 관문의 ⑥·④ 영상을 덮었고,
    남은 것은 ⑥ 1편·④ 2편뿐이다(D228). 폴더 이름에 **시각**을 넣으면 같은 이름으로
    덮는 일이 **구조적으로 불가능**해진다 - 수비 코드를 거치지 않는다.

    이름은 `<UTC 시각>` 또는 `<UTC 시각>_<run_id>`이고 **시각순으로 정렬된다**.
    """
    import time

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now))
    return Path(base) / (stamp if not run_id else f"{stamp}_{run_id}")


def bearing_cell(bearing_deg: float, *, frontal_deg: float = FRONTAL_DEG) -> str:
    """방위를 세 칸으로 (정면 띠는 따로 - 거기서는 좌우가 뜻을 잃는다)."""
    if abs(float(bearing_deg)) <= float(frontal_deg):
        return "정면"
    return "방위+" if float(bearing_deg) > 0 else "방위−"


def cell_of(row: dict, detector: str, *, frontal_deg: float = FRONTAL_DEG) -> str | None:
    """이 에피소드가 속한 칸. 담을 가치가 없으면 `None`.

    공 없는 에피소드는 **경보가 켜졌을 때만** 칸이 있다(헛경보 장면). 규칙 정책은
    경보 전까지 정지하므로(D174) 경보가 없는 공 없는 에피소드는 볼 것이 없다.
    """
    if not row.get("has_ball"):
        if not row.get("alarmed"):
            return None
        # 자기운동 헛경보는 **별 칸**이다 (D196의 44절): 사람 규칙은 경보 전까지
        # 정지하므로(D174) 관문 장면은 전부 정지 중이었고, 걸으며 속는 모습은
        # 학습된 정책에서만 찍힌다. 같은 칸에 담으면 정지 장면 둘이 먼저 차서
        # 자기운동 장면이 남지 않는다. 이동 상태를 모르는 기록은 예전 이름 그대로.
        state = row.get("movement_state")
        if state is None:
            return f"{detector}|헛경보"
        moving = str(state).lower() in MOVING_STATES
        return f"{detector}|헛경보({'이동' if moving else '정지'})"
    band = bearing_cell(row.get("bearing_deg") or 0.0, frontal_deg=frontal_deg)
    # **틀린 방향으로 움직여 맞은** 장면은 별 칸이다 (D219, 사용자 지목) `[확실]`:
    # 같은 칸(`맞음`)에 담으면 앞 두 개가 먼저 차서 이 장면이 남지 않는다.
    # 방향을 **모르면** 이 칸으로 보내지 않는다 - 틀렸다고 꾸미지 않는다(규칙 5).
    if row.get("hit") and row.get("direction_correct") is False:
        return f"{detector}|틀린방향·맞음|{band}"
    outcome = "맞음" if row.get("hit") else "피함"
    return f"{detector}|{outcome}|{band}"


class SceneBook:
    """칸마다 **앞 두 개**만 받는다 (규칙은 평가 전 커밋, D179)."""

    def __init__(self, *, per_cell: int = PER_CELL, seed: int | None = None):
        self.per_cell = int(per_cell)
        self.seed = None if seed is None else int(seed) + SCENE_SEED_OFFSET
        self.counts: dict[str, int] = {}
        self.taken: list[dict] = []

    def wants(self, cell: str | None) -> bool:
        if not cell:
            return False
        return self.counts.get(cell, 0) < self.per_cell

    def take(self, cell: str, **extra) -> str:
        """그 칸의 다음 자리를 쓰고 **파일 이름**을 돌려준다."""
        index = self.counts.get(cell, 0) + 1
        self.counts[cell] = index
        name = (cell.replace("|", "_").replace("방위+", "bearing_plus")
                .replace("방위−", "bearing_minus").replace("정면", "frontal")
                #: **긴 이름을 먼저** 바꾼다 - "맞음"을 먼저 바꾸면
                #: "틀린방향·맞음"이 쪼개져 한글이 파일 이름에 남는다
                .replace("틀린방향·맞음", "wrong_side_hit")
                .replace("피함", "avoid").replace("맞음", "hit")
                .replace("헛경보", "false_alarm"))
        filename = f"{name}_{index}.mp4"
        self.taken.append({"cell": cell, "index": index, "file": filename, **extra})
        return filename

    def as_dict(self) -> dict:
        return {"rule": ("녹화 전용 난수 흐름(seed + 20000)에서 칸마다 앞 "
                         f"{self.per_cell}개 - 예시이며 통계가 아니다"),
                "scene_seed": self.seed, "per_cell": self.per_cell,
                "cells": dict(sorted(self.counts.items())),
                "scenes": self.taken, "registered": "D179"}


# ------------------------------------------------------------------ #
# 겹쳐 그리기
# ------------------------------------------------------------------ #
def azimuth_to_x(azimuth_deg, *, width: int = 160, focal_px: float = FOCAL_PX) -> float:
    """방위각 → 화소 x (핀홀 모형의 정의, 근사가 아니다)."""
    import math

    return width / 2.0 + focal_px * math.tan(math.radians(float(azimuth_deg)))


def size_to_radius(size_deg, *, focal_px: float = FOCAL_PX) -> float:
    """각크기 → 화소 반지름."""
    import math

    return max(1.0, focal_px * math.tan(math.radians(float(size_deg)) / 2.0))


def _font(size: int):
    """한글이 그려지는 글꼴 (없으면 `None` - 그때는 cv2 라틴 글자로 떨어진다)."""
    try:
        from PIL import ImageFont
    except Exception:                                       # noqa: BLE001
        return None
    for path in FONT_CANDIDATES:
        if not Path(path).is_file():
            continue
        for index in range(6):
            try:
                font = ImageFont.truetype(path, size, index=index)
                box = font.getbbox("회피")
            except Exception:                               # noqa: BLE001
                continue
            if box and (box[2] - box[0]) > size * 0.8:      # 빈 칸이 아니다
                return font
    return None


def draw_text(image, lines, *, origin=(6, 4), size: int = 13, colour=(255, 255, 255)):
    """여러 줄을 왼쪽 위에 적는다. 한글 글꼴이 있으면 PIL로, 없으면 cv2로."""
    import numpy as np

    font = _font(size)
    if font is None:
        import cv2

        out = np.ascontiguousarray(image)
        for row, line in enumerate(lines):
            cv2.putText(out, str(line).encode("ascii", "replace").decode("ascii"),
                        (origin[0], origin[1] + size + row * (size + 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, size / 28.0, colour, 1, cv2.LINE_AA)
        return out
    from PIL import Image, ImageDraw

    canvas = Image.fromarray(np.ascontiguousarray(image)[..., ::-1])    # BGR → RGB
    draw = ImageDraw.Draw(canvas)
    for row, line in enumerate(lines):
        draw.text((origin[0], origin[1] + row * (size + 4)), str(line),
                  font=font, fill=tuple(int(c) for c in colour[::-1]))
    return np.asarray(canvas)[..., ::-1].copy()                          # RGB → BGR


def action_label(value) -> str:
    """스칼라 명령 → 행동 이름 (환경의 자르는 규칙과 **같은 임계값**)."""
    from scripts import f3_logic as f3

    if value is None:
        return "—"
    if float(value) > f3.DISCRETE3_THRESHOLD:
        return "좌"
    if float(value) < -f3.DISCRETE3_THRESHOLD:
        return "우"
    return "정지"


def side_label(value) -> str:
    if value is None or abs(float(value)) < 0.5:
        return "—"
    return "좌" if float(value) > 0 else "우"


def cell_scale_of(frames) -> float | None:
    """그 장면의 **좌·우 발화 최댓값** - 막대 눈금이다 (2026-10-27 결함).

    왜 장면마다 정하는가 `[확실]`: 이 값은 확률이 아니라 **창 발화 수**라 0~12까지
    간다. 천장을 1.0으로 두면 발화가 조금만 있어도 좌·우 둘 다 가득 차서
    "좌 6 · 우 12"가 같은 그림이 된다. 발화가 하나도 없으면 `None`이고 막대를
    그리지 않는다(규칙 5: 빈 막대는 "0으로 켰다"로 읽힌다).
    """
    values = []
    for _head, info, _third in frames:
        for key in ("cell_left", "cell_right"):
            value = (info or {}).get(key)
            if isinstance(value, (int, float)):
                values.append(float(value))
    return max(values) if values and max(values) > 0 else None


def overlay_lines(info: dict) -> list[str]:
    """겹쳐 쓸 글자 줄. 좌·우 판독 세포 발화는 **있을 때만** 적는다 (D219)."""
    score = info.get("score")
    lines = [f"{info.get('detector', '')} · 스텝 {info.get('step', '?')}",
             f"경보 {'켜짐' if info.get('latched') else '꺼짐'}"
             + (f" (점수 {score:.3f})" if isinstance(score, (int, float)) else ""),
             f"판독 방향 {side_label(info.get('direction'))} · "
             f"행동 {action_label(info.get('action'))}",
             ("공 없음 (헛경보 장면)" if info.get("has_ball") is False
              else f"방위 {info.get('bearing_deg')}°")]
    left, right = info.get("cell_left"), info.get("cell_right")
    if isinstance(left, (int, float)) or isinstance(right, (int, float)):
        def shown(value):
            return "-" if not isinstance(value, (int, float)) else f"{value:.2f}"

        scale = info.get("cell_scale")
        tail = (f" (눈금 {scale:g})" if isinstance(scale, (int, float)) else "")
        lines.append(f"좌 GF {shown(left)} · 우 GF {shown(right)}{tail}")
    return lines


def _draw_cell_bars(view, info: dict, *, height: int = 44, width: int = 14):
    """좌·우 판독 세포 발화를 **막대 둘**로 그린다 (오른쪽 아래, D219).

    값이 없으면 아무것도 그리지 않는다 - 빈 막대는 "0으로 켰다"로 읽힌다(규칙 5).
    막대 높이는 `info["cell_scale"]`(그 장면의 최댓값)을 천장으로 둔다 - 눈금이
    없으면 그리지 않는다(2026-10-27: 1.0을 천장으로 둬서 늘 가득 찼다).
    """
    import cv2

    left, right = info.get("cell_left"), info.get("cell_right")
    scale = info.get("cell_scale")
    if not (isinstance(left, (int, float)) or isinstance(right, (int, float))):
        return view
    if not isinstance(scale, (int, float)) or float(scale) <= 0:
        return view
    rows, cols = view.shape[0], view.shape[1]
    base_y = rows - 6
    for order, (value, label) in enumerate(((left, "L"), (right, "R"))):
        x0 = cols - 6 - (2 - order) * (width + 6)
        cv2.rectangle(view, (x0, base_y - height), (x0 + width, base_y),
                      (90, 90, 90), 1)
        if not isinstance(value, (int, float)):
            continue
        share = max(0.0, min(1.0, float(value) / float(scale)))
        filled = int(round(share * height))
        if filled > 0:
            cv2.rectangle(view, (x0 + 1, base_y - filled),
                          (x0 + width - 1, base_y - 1), (60, 220, 255), -1)
        cv2.putText(view, label, (x0 + 2, base_y + 5), cv2.FONT_HERSHEY_PLAIN,
                    0.6, (200, 200, 200), 1, cv2.LINE_AA)
    return view


def compose(head_gray, info: dict, third_person=None, *, crop_rows: int = 55,
            scale: int = 3):
    """한 프레임 - 왼쪽 3인칭, 오른쪽 로봇 시점(겹쳐 그린 것). BGR uint8.

    `head_gray`는 0~255 회색 배열(행 × 열)이다 - 인코더가 받는 것과 **같은 배열**이고,
    상단 `crop_rows`행이 인코더가 실제로 보는 영역이다(`CLOSED_LOOP_SETTINGS`).
    """
    import cv2
    import numpy as np

    head = np.clip(np.asarray(head_gray, dtype=float), 0, 255).astype("uint8")
    view = cv2.cvtColor(head, cv2.COLOR_GRAY2BGR)
    # 인코더가 보지 않는 아래쪽을 어둡게 하고 경계선을 긋는다
    view[crop_rows:] = (view[crop_rows:] * 0.35).astype("uint8")
    cv2.line(view, (0, crop_rows), (view.shape[1] - 1, crop_rows), (80, 200, 255), 1)
    if info.get("detected") and info.get("azimuth_deg") is not None:
        x = int(round(azimuth_to_x(info["azimuth_deg"], width=view.shape[1])))
        radius = int(round(size_to_radius(info.get("size_deg") or 1.0)))
        colour = (0, 0, 255) if info.get("latched") else (0, 255, 255)
        cv2.rectangle(view, (x - radius, 0), (x + radius, crop_rows),
                      colour, 1)
        cv2.line(view, (x, 0), (x, crop_rows), colour, 1)
    view = cv2.resize(view, (view.shape[1] * scale, view.shape[0] * scale),
                      interpolation=cv2.INTER_NEAREST)
    view = _draw_cell_bars(view, info)
    view = draw_text(view, overlay_lines(info))
    if third_person is None:
        return view
    third = np.ascontiguousarray(np.asarray(third_person, dtype="uint8"))
    if third.ndim == 2:
        third = cv2.cvtColor(third, cv2.COLOR_GRAY2BGR)
    else:
        third = third[..., :3][..., ::-1]                   # RGB → BGR
    height = view.shape[0]
    width = int(round(third.shape[1] * height / third.shape[0]))
    third = cv2.resize(third, (width, height), interpolation=cv2.INTER_AREA)
    third = draw_text(third, ["3인칭"], size=13)
    return np.concatenate([third, view], axis=1)


def _video_writer(path, *, fps: float = 50.0):
    """mp4 작성기. **F-1 녹화와 같은 수단**이다 (`scripts/f1_record.py`).

    cv2를 쓰지 않는 이유 `[확실]`: 관문이 도는 isaac_env의 cv2 4.14.0은 mp4v·avc1·
    H264·XVID 전부 `VideoWriter`를 열지 못하고(MJPG/.avi만 열린다) **파일을 만들지
    않은 채 조용히 돌아온다**. imageio는 두 환경에 같은 버전으로 있고 ffmpeg로
    인코딩하므로 cv2 코덱 유무와 무관하다. `macro_block_size=1`은 160×120을
    16의 배수로 **늘리지 않게** 한다(F-1과 같다).
    """
    import imageio.v2 as imageio

    return imageio.get_writer(str(path), fps=float(fps), macro_block_size=1)


def write_video(frames, path, *, fps: float = 50.0) -> dict:
    """프레임 목록 → mp4. 쓴 장면의 요약을 돌려준다 (0프레임이면 쓰지 않는다).

    **쓰지 못했으면 올린다** (규칙 5·6): 예전에는 `written: False`를 돌려줬고
    호출하는 쪽의 `if written:`이 사전을 참으로 읽어 성공 줄을 찍었다 - 로그에는
    30편이 찍히고 폴더는 비어 있었다(2026-10-22 결함).
    """
    import numpy as np

    if not frames:
        return {"file": str(path), "n_frames": 0, "written": False}
    # 겹쳐 그리기는 cv2(**BGR**)로 하고 쓰기는 imageio(**RGB**)로 한다 `[확실]`:
    # 변환하지 않으면 빨강과 파랑이 뒤바뀐다 - 자르는 선 (80, 200, 255)는 BGR에서
    # 주황이지만 RGB로 읽으면 하늘색이 된다.
    frames = [np.ascontiguousarray(f[..., ::-1]) if getattr(f, "ndim", 0) == 3
              and f.shape[2] == 3 else np.ascontiguousarray(f) for f in frames]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    writer = _video_writer(path, fps=fps)
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()
    if not Path(path).is_file() or Path(path).stat().st_size == 0:
        raise RuntimeError(
            f"영상을 쓰지 못했다: {path} (프레임 {len(frames)}개). 인코더를 "
            "확인한다 - 이 환경의 cv2는 mp4를 열지 못하고 imageio+ffmpeg가 필요하다")
    return {"file": str(path), "n_frames": len(frames), "fps": float(fps),
            "size": [int(width), int(height)], "written": True,
            "bytes": Path(path).stat().st_size}


class SceneRecorder:
    """에피소드를 환경별로 담아 두고, 끝날 때 **그 칸이 필요하면** 영상으로 쓴다.

    담는 환경 수를 `record_envs`로 제한한다 `[확실]`: 32환경 × 160스텝 전부를 들고
    있으면 기억이 수 GB가 된다. 장면은 **예시**이므로 앞 몇 환경이면 된다.
    """

    def __init__(self, detector: str, *, record_envs: int = 4, fps: float = 50.0,
                 out_dir=VIDEO_DIR, book: SceneBook | None = None,
                 crop_rows: int = 55, timeline: bool = True,
                 allow_existing: bool = False):
        #: 이미 영상이 있는 폴더에는 쓰지 않는다 - 실행별 폴더(`run_video_dir`)에
        #: 더해 **한 겹 더** 막는다 (D230). 일부러 덮으려면 `allow_existing`.
        if not allow_existing and Path(out_dir).is_dir():
            there = sorted(Path(out_dir).glob("*.mp4"))
            if there:
                raise SystemExit(
                    f"이 폴더에 **이미 영상이 있다**: {out_dir}\n"
                    f"  {len(there)}편 (예: {there[0].name})\n"
                    f"  같은 이름으로 덮으면 그 장면은 다시 나오지 않는다 (D228).\n"
                    f"  `f3_record.run_video_dir(...)`로 실행별 폴더를 쓰거나, "
                    f"일부러 덮으려면 allow_existing=True를 준다")
        self.detector = str(detector)
        self.timeline = bool(timeline)
        self.record_envs = int(record_envs)
        self.fps = float(fps)
        self.out_dir = Path(out_dir)
        self.book = book if book is not None else SceneBook()
        self.crop_rows = int(crop_rows)
        self.buffers: dict[int, list] = {i: [] for i in range(self.record_envs)}
        self.written: list[dict] = []

    def push(self, step, head_frames, diagnostics: dict, actions,
             third_person=None, bearings=None) -> None:
        """한 스텝. `head_frames[i]`는 i번 환경의 회색 프레임이다.

        `step`은 스칼라 또는 **환경별 목록**이다 - 환경마다 에피소드 시각이 다르다(D142).
        """
        for env_id in range(self.record_envs):
            if env_id >= len(head_frames):
                break
            info = {"detector": self.detector,
                    "step": _step_at(step, env_id),
                    "score": _at(diagnostics.get("score"), env_id),
                    "latched": bool(_at(diagnostics.get("latched"), env_id)),
                    "detected": bool(_at(diagnostics.get("detected"), env_id)),
                    "azimuth_deg": _at(diagnostics.get("azimuth_deg"), env_id),
                    "size_deg": _at(diagnostics.get("size_deg"), env_id),
                    "direction": _at(diagnostics.get("side"), env_id),
                    # 좌·우 판독 세포의 발화 특징 (D219: 같은 프레임에 그린다)
                    "cell_left": _at(diagnostics.get("cell_left"), env_id),
                    "cell_right": _at(diagnostics.get("cell_right"), env_id),
                    "action": _at(actions, env_id),
                    "bearing_deg": _at(bearings, env_id)}
            third = None if third_person is None else _at(third_person, env_id)
            self.buffers[env_id].append((head_frames[env_id], info, third))

    def finish_episode(self, env_id: int, row: dict) -> dict | None:
        """그 환경의 에피소드가 끝났다. 칸이 필요하면 쓰고, 아니면 버린다."""
        frames = self.buffers.get(int(env_id)) or []
        self.buffers[int(env_id)] = []
        cell = cell_of(row, self.detector)
        if not frames or not self.book.wants(cell):
            return None
        filename = self.book.take(cell, env_id=int(env_id),
                                  bearing_deg=row.get("bearing_deg"),
                                  hit=row.get("hit"), has_ball=row.get("has_ball"),
                                  n_frames=len(frames))
        scale = cell_scale_of(frames)
        composed = [compose(head, {**info, "has_ball": row.get("has_ball"),
                                   "cell_scale": scale}, third,
                            crop_rows=self.crop_rows)
                    for head, info, third in frames]
        written = write_video(composed, self.out_dir / filename, fps=self.fps)
        written.update({"cell": cell, "env_id": int(env_id)})
        if self.timeline:
            written["timeline"] = str(self._write_timeline(filename, frames, row,
                                                           cell))
        self.written.append(written)
        return written

    def _write_timeline(self, filename: str, frames, row: dict, cell: str) -> Path:
        """같은 장면의 **스텝별 값**을 파일로 남긴다 (그림 ⑧의 입력).

        왜 영상 말고 파일인가 `[확실]`: 그림은 숫자를 읽어 그려야 하고, 겹쳐 그린
        영상에서 값을 되읽을 수는 없다. 쓰는 값은 겹쳐 그린 것과 **같은 자료**다.
        """
        path = self.out_dir / (Path(filename).stem + "_timeline.json")
        steps = [{"step": info.get("step"), "score": info.get("score"),
                  "latched": bool(info.get("latched")),
                  "detected": bool(info.get("detected")),
                  "azimuth_deg": info.get("azimuth_deg"),
                  "size_deg": info.get("size_deg"),
                  "direction": info.get("direction"),
                  "action": info.get("action"),
                  "bearing_deg": info.get("bearing_deg"),
                  # 좌·우 판독 세포 발화 (D219) - 그림은 영상이 아니라 이 파일로 그린다
                  "cell_left": info.get("cell_left"),
                  "cell_right": info.get("cell_right")}
                 for _, info, _ in frames]
        payload = {"stage": "f3_timeline", "registered": "D155 · D179 · D196",
                   #: 막대 눈금 = 이 장면의 좌·우 발화 최댓값 (D219)
                   "cell_scale": cell_scale_of(frames),
                   "detector": self.detector, "cell": cell, "video": filename,
                   "fps": self.fps, "n_steps": len(steps),
                   "episode": {k: row.get(k) for k in
                               ("has_ball", "hit", "fell", "bearing_deg",
                                "episode_steps", "alarmed", "movement_state")},
                   "steps": steps,
                   "note": ("[확실] 한 장면의 값이다 - **예시이며 통계가 아니다**"
                            "(D179). 겹쳐 그린 영상과 같은 자료다")}
        path.write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                   default=str) + "\n", encoding="utf-8")
        return path

    def report(self) -> dict:
        return {"detector": self.detector, "record_envs": self.record_envs,
                "written": self.written, "selection": self.book.as_dict(),
                "note": "[확실] 예시 장면이다 - 통계가 아니다 (D179)"}


def _step_at(step, index: int) -> int:
    """스칼라면 그대로, 목록이면 그 환경의 값."""
    if hasattr(step, "__len__") or hasattr(step, "__getitem__"):
        value = _at(step, index)
        return int(value) if value is not None else -1
    return int(step)


def _at(values, index: int):
    if values is None:
        return None
    try:
        return values[index]
    except Exception:                                       # noqa: BLE001
        return None
