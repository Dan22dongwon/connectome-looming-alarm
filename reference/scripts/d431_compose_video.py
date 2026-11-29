"""D431 - 렌더 원본 + 실제 궤적 기록 → 휴대폰용 MP4 (영상 제작용, 연구 측정 아님).

입력은 `f4_stand_dodge_eval.py --video_env`가 쓴 것뿐이다:
  raw_<side>_<view>.mp4  (Newton GL, 50 fps, 시뮬레이션 프레임 그대로)
  trace_<side>.json      (같은 순간의 실제 상태: 횡이동 · 명령 · 발 접촉 · 들림 수)
  f4_video_d431_P.json   (그 실행의 환경별 복귀 시각)

화면 표시는 기록된 값만 쓴다. 프레임을 새로 만들거나 보간·평활하지 않는다
(요약 영상의 느린 재생은 같은 프레임을 반복할 뿐이다).

    ~/miniforge3/envs/isaac_env/bin/python scripts/d431_compose_video.py \
        --src reports/video_d431 --out ~/robot_videos
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 50
VW, VH = 960, 720
W, H = 1920, 1080
PRE_END, DRIVE_END, TOTAL = 3.0, 4.5, 34.5
FONT_KR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_KR_B = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
KR_INDEX = 1                         # .ttc 안의 KR 글꼴
PHASE_COLOR = {"STAND": (46, 160, 67), "DODGE": (214, 69, 65),
               "RECOVER": (230, 150, 30), "HOLD": (40, 110, 200)}
PHASE_KR = {"STAND": "초기 정지", "DODGE": "회피 명령", "RECOVER": "정지 복귀 중",
            "HOLD": "정지 유지"}
BG = (18, 22, 28)
FG = (235, 238, 242)
DIM = (150, 158, 168)


def font(size, bold=False):
    return ImageFont.truetype(FONT_KR_B if bold else FONT_KR, size, index=KR_INDEX)


def phase_of(t, hold_from):
    if t <= PRE_END:
        return "STAND"
    if t <= DRIVE_END:
        return "DODGE"
    return "RECOVER" if t < hold_from else "HOLD"


def read_frames(path):
    """원본 영상을 프레임 단위로 읽는다 (rgb24)."""
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo",
                             "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    size = VW * VH * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, np.uint8).reshape(VH, VW, 3)
    proc.wait()


def writer(path):
    return subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
         "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


class Side:
    """한 쪽(좌/우) 회피의 기록과 미리 그린 시간축."""

    def __init__(self, src: Path, side: str, run: dict):
        self.side = side
        self.trace = json.loads((src / f"trace_{side}.json").read_text(encoding="utf-8"))
        self.frames = self.trace["frames"]
        env = int(self.trace["env"])
        self.recovery_s = run["rows"][f"dodge_{side}"]["recovery_s_per_env"][env]
        self.hold_from = (DRIVE_END + self.recovery_s if self.recovery_s is not None
                          else float("inf"))
        rel = min(self.frames, key=lambda f: abs(f["t_s"] - DRIVE_END))
        self.lat_release = rel["lateral_from_start_m"]
        self.lifts_release = rel["lift_events_cum"]
        self.sign = float(self.trace["sign"])

    def lifts_after_release(self, f):
        if f["t_s"] <= DRIVE_END:
            return None
        return [a - b for a, b in zip(f["lift_events_cum"], self.lifts_release)]


def draw_panel(img, box, side: Side, i, *, compact=False):
    """정보 판: 시간 · 상태 · 명령 · 횡이동 · 추가 이동 · 발 접촉 + 시간축 그래프."""
    x0, y0, x1, y1 = box
    d = ImageDraw.Draw(img)
    d.rectangle(box, fill=BG)
    f = side.frames[i]
    t = f["t_s"]
    ph = phase_of(t, side.hold_from)
    big, mid, small = (font(30, True), font(22), font(17)) if compact else \
        (font(40, True), font(28), font(20))
    pad = 16
    # 상태 띠
    bw = d.textlength(ph, font=big)
    kw = d.textlength(PHASE_KR[ph], font=small if compact else mid)
    d.rounded_rectangle((x0 + pad, y0 + pad, x0 + pad + 14 + bw + 16 + kw + 16,
                         y0 + pad + (50 if compact else 62)), 10, fill=PHASE_COLOR[ph])
    d.text((x0 + pad + 14, y0 + pad + 4), f"{ph}", font=big, fill=(255, 255, 255))
    d.text((x0 + pad + 14 + bw + 16, y0 + pad + (12 if compact else 16)),
           PHASE_KR[ph], font=small if compact else mid, fill=(255, 255, 255))
    d.text((x0 + pad, y0 + pad + (58 if compact else 74)),
           f"시뮬레이션 시간  {t:6.2f} s", font=mid, fill=FG)
    lat = f["lateral_from_start_m"]
    extra = None if t <= DRIVE_END else lat - side.lat_release
    lines = [
        ("속도 명령 vy", f"{f['cmd_vy_m_s']:+.2f} m/s"),
        ("실제 횡이동 (+왼쪽)", f"{lat:+.3f} m"),
        ("실제 횡속도", f"{f['vy_body_m_s']:+.2f} m/s"),
        ("해제 후 추가 이동", "—" if extra is None else f"{extra:+.3f} m"),
    ]
    ly = y0 + pad + (92 if compact else 118)
    for k, (name, val) in enumerate(lines):
        d.text((x0 + pad, ly + k * (27 if compact else 34)), name, font=small, fill=DIM)
        d.text((x0 + pad + (170 if compact else 210), ly + k * (27 if compact else 34) - 3),
               val, font=mid, fill=FG)
    # 발 접촉
    cx = x0 + (440 if compact else 560)
    d.text((cx, y0 + pad), "발 접촉 (> 1 N)", font=small, fill=DIM)
    after = side.lifts_after_release(f)
    for k, name in enumerate(("왼발", "오른발")):
        ok_now = f["touching_now"][k]
        ok_all = f["all_touching_since_last_frame"][k]
        col = (46, 190, 80) if ok_all else ((230, 170, 40) if ok_now else (220, 60, 60))
        txt = "접촉" if ok_all else ("깜박임" if ok_now else "떨어짐")
        yy = y0 + pad + 30 + k * (44 if compact else 52)
        d.ellipse((cx, yy, cx + 30, yy + 30), fill=col)
        d.text((cx + 40, yy - 2), f"{name} {txt}", font=mid, fill=FG)
        if after is not None:
            d.text((cx + 40, yy + (24 if compact else 30)),
                   f"해제 후 들림 {after[k]}회", font=small, fill=DIM)
    # 시간축 그래프 (0 ~ 34.5 s) - 지금까지의 **기록**만 그린다
    if compact:
        gx0, gx1, gy0, gy1 = x0 + 470, x1 - 40, y0 + 185, y1 - 30
    else:
        gx0, gx1, gy0, gy1 = x0 + 880, x1 - 44, y0 + 46, y1 - 34
    draw_timeline(d, (gx0, gy0, gx1, gy1), side, i, small)


def draw_timeline(d, box, side: Side, i, small):
    gx0, gy0, gx1, gy1 = box
    span = gx1 - gx0

    def X(t):
        return gx0 + span * t / TOTAL

    strip_h = 9
    # 상태 띠
    for a, b, ph in ((0, PRE_END, "STAND"), (PRE_END, DRIVE_END, "DODGE"),
                     (DRIVE_END, min(side.hold_from, TOTAL), "RECOVER"),
                     (min(side.hold_from, TOTAL), TOTAL, "HOLD")):
        d.rectangle((X(a), gy1 - strip_h, X(b), gy1), fill=PHASE_COLOR[ph])
    # 발 접촉 띠 2줄 (프레임마다: 초록 = 계속 접촉, 빨강 = 그 사이 한 번이라도 떨어짐)
    for k in range(2):
        ys = gy1 - strip_h - 6 - (k + 1) * (strip_h + 3)
        prev_x = X(0)
        for j in range(i + 1):
            fr = side.frames[j]
            xr = X(fr["t_s"])
            col = (46, 190, 80) if fr["all_touching_since_last_frame"][k] else (220, 60, 60)
            d.rectangle((prev_x, ys, max(xr, prev_x + 1), ys + strip_h), fill=col)
            prev_x = xr
    # 횡이동 곡선
    cy0, cy1 = gy0, gy1 - strip_h - 6 - 2 * (strip_h + 3) - 10
    vmax = 3.0

    def Y(v):
        return cy1 - (cy1 - cy0) * (v * side.sign) / vmax

    for v in (0.0, 1.0, 2.0, 3.0):
        d.line((gx0, Y(v * side.sign), gx1, Y(v * side.sign)), fill=(50, 56, 66))
        d.text((gx0 - 4, Y(v * side.sign) - 9), f"{v:.0f} m", font=small, fill=DIM,
               anchor="ra")
    for tt in (PRE_END, DRIVE_END):
        d.line((X(tt), cy0, X(tt), gy1), fill=(90, 96, 106))
    for tt in (0, 10, 20, 30):
        d.text((X(tt), gy1 + 4), f"{tt} s", font=small, fill=DIM, anchor="ma")
    pts = [(X(fr["t_s"]), Y(fr["lateral_from_start_m"])) for fr in side.frames[: i + 1]]
    if len(pts) > 1:
        d.line(pts, fill=(255, 220, 90), width=3)
    d.text((gx0, cy0 - 34), "실제 횡이동 (출발점 기준, 회피 방향 +) · 띠: 오른발 / 왼발 접촉 · 상태",
           font=small, fill=DIM)
    d.line((X(side.frames[i]["t_s"]), cy0, X(side.frames[i]["t_s"]), gy1),
           fill=(255, 255, 255), width=2)


def label(img, xy, text, size=24):
    d = ImageDraw.Draw(img)
    f = font(size, True)
    x, y = xy
    bb = d.textbbox((x, y), text, font=f)
    d.rectangle((bb[0] - 8, bb[1] - 5, bb[2] + 8, bb[3] + 5), fill=(0, 0, 0))
    d.text((x, y), text, font=f, fill=(255, 255, 255))


def footer(img, meta, extra=""):
    d = ImageDraw.Draw(img)
    text = (f"Isaac Lab · Newton(MJWarp) 시뮬레이션 실제 궤적 · env {meta['env']} · 시드 "
            f"{meta['seed']} · R0clip {meta['sha'][:8]} · pose1 + 킥 OFF · 손 자르기 ON · "
            f"GF 경보 미사용(명령은 시간표로 입력) · 충돌 형상 렌더 {extra}")
    d.rectangle((0, H - 34, W, H), fill=(0, 0, 0))
    d.text((12, H - 30), text, font=font(18), fill=(200, 205, 212))


def compose_side(src, side: Side, meta, out_path, frame_list=None, notes=None):
    front = list(read_frames(src / f"raw_{side.side}_front.mp4"))
    obl = list(read_frames(src / f"raw_{side.side}_oblique.mp4"))
    assert len(front) == len(obl) == len(side.frames), (len(front), len(side.frames))
    order = frame_list if frame_list is not None else list(range(len(side.frames)))
    w = writer(out_path)
    side_kr = "왼쪽" if side.side == "left" else "오른쪽"
    for n, i in enumerate(order):
        img = Image.new("RGB", (W, H), BG)
        img.paste(Image.fromarray(front[i]), (0, 0))
        img.paste(Image.fromarray(obl[i]), (VW, 0))
        label(img, (14, 12), f"정면 (고정 카메라) · {side_kr} 회피")
        label(img, (VW + 14, 12), "뒤쪽 사선 (고정 카메라)")
        if notes and notes[n]:
            label(img, (14, 66), notes[n], size=26)
        draw_panel(img, (0, VH, W, H - 34), side, i)
        footer(img, meta)
        w.stdin.write(np.asarray(img).tobytes())
    w.stdin.close()
    if w.wait() != 0:
        raise SystemExit(f"ffmpeg 실패: {out_path}")


def compose_comparison(src, sides, meta, out_path, frame_list=None, notes=None):
    fronts = {s.side: list(read_frames(src / f"raw_{s.side}_front.mp4")) for s in sides}
    n_frames = min(len(s.frames) for s in sides)
    order = frame_list if frame_list is not None else list(range(n_frames))
    w = writer(out_path)
    for n, i in enumerate(order):
        img = Image.new("RGB", (W, H), BG)
        for k, s in enumerate(sides):
            img.paste(Image.fromarray(fronts[s.side][i]), (k * VW, 0))
            label(img, (k * VW + 14, 12),
                  f"{'왼쪽' if s.side == 'left' else '오른쪽'} 회피 · 정면 (고정 카메라)")
            draw_panel(img, (k * VW, VH, (k + 1) * VW, H - 34), s, i, compact=True)
        ImageDraw.Draw(img).line((VW, 0, VW, H - 34), fill=(0, 0, 0), width=4)
        if notes and notes[n]:
            label(img, (14, 66), notes[n], size=26)
        footer(img, meta, "· 같은 시간축")
        w.stdin.write(np.asarray(img).tobytes())
    w.stdin.close()
    if w.wait() != 0:
        raise SystemExit(f"ffmpeg 실패: {out_path}")


def summary_plan():
    """요약: 2.0~8.5 s 실시간 → 3.0~4.6 s 0.25배속(같은 프레임 4번) → 33.5~34.5 s."""
    def idx(t):
        return int(round(t * FPS)) - 1
    order, notes = [], []
    for i in range(idx(2.0), idx(8.5) + 1):
        order.append(i)
        notes.append("요약 1/3 · 실시간 (2.0~8.5 s)")
    for i in range(idx(3.0), idx(4.6) + 1):
        order += [i] * 4
        notes += ["요약 2/3 · 회피 구간 0.25배속 (같은 프레임 반복, 보간 없음)"] * 4
    for i in range(idx(33.5), idx(34.5) + 1):
        order.append(i)
        notes.append("요약 3/3 · 실시간 마지막 1초 (8.5~33.5 s 생략)")
    return order, notes


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="reports/video_d431")
    ap.add_argument("--out", default=str(Path.home() / "robot_videos"))
    ap.add_argument("--run_json", default="reports/video_d431/f4_video_d431_P.json")
    args = ap.parse_args(argv)
    src, out = Path(args.src), Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    run = json.loads(Path(args.run_json).read_text(encoding="utf-8"))
    setup = run["setup"]
    sides = [Side(src, s, run) for s in ("left", "right")]
    meta = {"env": sides[0].trace["env"], "seed": 20261119,
            "sha": setup["checkpoint_sha256"]}
    order, notes = summary_plan()
    jobs = []
    for s in sides:
        jobs.append((out / f"g1_stand_dodge_{s.side}.mp4",
                     lambda p, s=s: compose_side(src, s, meta, p)))
        jobs.append((out / f"g1_stand_dodge_{s.side}_summary.mp4",
                     lambda p, s=s: compose_side(src, s, meta, p, order, notes)))
    jobs.append((out / "g1_stand_dodge_comparison.mp4",
                 lambda p: compose_comparison(src, sides, meta, p)))
    jobs.append((out / "g1_stand_dodge_comparison_summary.mp4",
                 lambda p: compose_comparison(src, sides, meta, p, order, notes)))
    for path, fn in jobs:
        if path.exists():
            raise SystemExit(f"덮어쓰지 않는다: {path}")
    for path, fn in jobs:
        print("[d431] ", path, flush=True)
        fn(path)


if __name__ == "__main__":
    main()
