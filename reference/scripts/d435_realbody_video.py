"""D435 - 실제 G1 외형 영상 (CPU 렌더, 영상 제작용 · 연구 측정 아님).

입력 (전부 D435 실행 `reports/video_d435/`의 기록):
  trace_<side>.json   프레임(50 fps)마다 몸통 위치·자세, 관절각 37, 링크 위치 44, 발 자세, 접촉
  f4_video_d435_P.json   그 실행의 환경별 복귀 시각
외형: `g1.usd` 시각 메시 43개를 D434의 FK(링크 44, 관절 축·연결 그대로)로 붙인다. 보간·평활 없음.

멈춤 규칙(D435): 프레임마다 FK 발 위치 대 시뮬레이터 발 위치 차 > 1e-4 m이면 멈춘다.

    env -u PYTHONPATH CUDA_VISIBLE_DEVICES= ~/miniforge3/envs/isaac_env/bin/python \
        scripts/d435_realbody_video.py check|render|compose
"""
from __future__ import annotations

import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d431_compose_video as cv          # noqa: E402  (판·글꼴·인코더를 그대로 쓴다)
import d434_g1_visual_check as vc        # noqa: E402  (USD 읽기·FK)

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "reports/video_d435"
OUT_DIR = Path.home() / "robot_videos"
FOOT_TOL_M = 1e-4
SIDES = ("left", "right")
VIEWS = {"front": (800, 720), "side": (640, 720), "feet": (480, 720)}
VIEW_KR = {"front": "정면 (고정 카메라)", "side": "측면 (몸통 추적 카메라)",
           "feet": "발 확대 (추적)"}

_G = {}


# ------------------------------------------------------------- 자산 ---------- #
def load_assets():
    links, joints, vis, col = vc.load_usd()
    from pxr import Usd, UsdShade

    st = Usd.Stage.Open(str(vc.USD))
    # 색: 재질 이름이 `material_RRGGBB` 꼴이다 - 그 색을 쓴다 (읽지 못하면 회색)
    for link, items in vis.items():
        prim = st.GetPrimAtPath(f"/g1/{link}/visuals/mesh_0")
        name = ""
        if prim:
            mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            name = mat.GetPrim().GetName() if mat else ""
        hexpart = name.rsplit("_", 1)[-1]
        if len(hexpart) == 6:
            try:
                rgb = tuple(int(hexpart[i:i + 2], 16) / 255 for i in (0, 2, 4))
                for it in items:
                    it["color"] = tuple(0.15 + 0.85 * c for c in rgb)
            except ValueError:
                pass
    return links, joints, vis, col


def frame_pose(links, joints, trace, f):
    q = dict(zip(trace["joint_names"], f["joint_pos"]))
    x, y, z, w = f["root_quat_xyzw"]
    root_w = vc.T(vc.quat_wxyz_to_R(w, x, y, z), np.array(f["root_pos_w"], float))
    return vc.fk(links, joints, root_w, q)


# ------------------------------------------------------------- 검사 ---------- #
def check():
    links, joints, vis, col = load_assets()
    report = {}
    for side in SIDES:
        tr = json.loads((SRC / f"trace_{side}.json").read_text(encoding="utf-8"))
        bnames = tr["body_names"]
        worst_foot = worst_link = 0.0
        worst_link_name = None
        below = 0
        min_z = 1e9
        min_z_link = None
        for i, f in enumerate(tr["frames"]):
            pose = frame_pose(links, joints, tr, f)
            for k, link in enumerate(("left_ankle_roll_link", "right_ankle_roll_link")):
                err = float(np.linalg.norm(pose[link][:3, 3] - np.array(f["feet_pos_w"][k])))
                worst_foot = max(worst_foot, err)
                if err > FOOT_TOL_M:
                    raise SystemExit(f"[D435 멈춤] {side} 프레임 {i} t={f['t_s']} {link} "
                                     f"FK 대 시뮬레이터 {err:.3e} m > {FOOT_TOL_M} m")
            for name, p in zip(bnames, f["body_pos_w"]):
                if name in pose:
                    e = float(np.linalg.norm(pose[name][:3, 3] - np.array(p)))
                    if e > worst_link:
                        worst_link, worst_link_name = e, name
            fz = 1e9
            for link, items in vis.items():
                for it in items:
                    M = pose[link] @ it["rel"]
                    z = float(((M[:3, :3] @ it["pts"].T).T[:, 2] + M[2, 3]).min())
                    if z < fz:
                        fz, zl = z, link
            if fz < min_z:
                min_z, min_z_link = fz, zl
            below += fz < -0.005
        report[side] = {"frames": len(tr["frames"]), "max_foot_err_m": worst_foot,
                        "max_link_err_m": worst_link, "max_link_err_name": worst_link_name,
                        "links_compared": len(set(bnames) & set(links)),
                        "visual_min_z_m": min_z, "visual_min_z_link": min_z_link,
                        "frames_visual_below_minus_5mm": int(below)}
        print(side, report[side], flush=True)
    (SRC / "d435_fk_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    return report


# ------------------------------------------------------------- 그리기 -------- #
def cameras(trace, f, view):
    f0 = trace["frames"][0]
    x, y, z, w = f0["root_quat_xyzw"]
    R0 = vc.quat_wxyz_to_R(w, x, y, z)
    yaw = np.arctan2(R0[1, 0], R0[0, 0])
    fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    left = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    sign = float(trace["sign"])
    start = np.array(f0["root_pos_w"][:2] + [0.0])
    root = np.array(f["root_pos_w"][:2] + [0.0])
    up = np.array([0, 0, 1.0])
    if view == "front":                   # 고정 - 회피 경로 가운데를 본다
        mid = start + left * sign * 1.4
        return mid + fwd * 5.6 + up * 1.0, mid + up * 0.6, 37.0
    if view == "side":                    # 몸통 위치를 그대로 따라간다 (평활 없음)
        return root - left * sign * 3.0 + fwd * 0.4 + up * 0.85, root + up * 0.55, 38.0
    return (root + fwd * 1.15 - left * sign * 0.55 + up * 0.32,
            root + up * 0.07, 46.0)       # 발 확대


def draw_grid(d, eye, fwd, right, upv, f, w, h, center):
    near = 0.05
    cx, cy = np.floor(center[0] / 0.5) * 0.5, np.floor(center[1] / 0.5) * 0.5
    for k in np.arange(-6, 6.01, 0.5):
        for a, b in (((cx + k, cy - 6, 0), (cx + k, cy + 6, 0)),
                     ((cx - 6, cy + k, 0), (cx + 6, cy + k, 0))):
            A, B = np.array(a) - eye, np.array(b) - eye
            za, zb = A @ fwd, B @ fwd
            if za < near and zb < near:
                continue
            if za < near:
                A = A + (B - A) * (near - za) / (zb - za)
                za = near
            if zb < near:
                B = B + (A - B) * (near - zb) / (za - zb)
                zb = near
            pa = (w / 2 + f * (A @ right) / za, h / 2 - f * (A @ upv) / za)
            pb = (w / 2 + f * (B @ right) / zb, h / 2 - f * (B @ upv) / zb)
            major = abs(round(k) - k) < 1e-6
            d.line([pa, pb], fill=(178, 186, 198) if major else (205, 211, 220),
                   width=2 if major else 1)


def render_frame(V, F, C, eye, target, w, h, fov):
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    upv = np.cross(right, fwd)
    f = (h / 2) / np.tan(np.radians(fov) / 2)
    img = Image.new("RGB", (w, h), (232, 235, 240))
    d = ImageDraw.Draw(img)
    draw_grid(d, eye, fwd, right, upv, f, w, h, target)
    rel = V - eye
    x, y, z = rel @ right, rel @ upv, rel @ fwd
    u, v = w / 2 + f * x / np.maximum(z, 1e-6), h / 2 - f * y / np.maximum(z, 1e-6)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    n /= (np.linalg.norm(n, axis=1) + 1e-12)[:, None]
    light = -fwd + 0.7 * upv + 0.3 * right
    light /= np.linalg.norm(light)
    shade = 0.32 + 0.68 * np.abs(n @ light)
    zt = z[F]
    keep = zt.min(1) > 0.05
    uu, vv = u[F], v[F]
    keep &= (uu.max(1) > 0) & (uu.min(1) < w) & (vv.max(1) > 0) & (vv.min(1) < h)
    idx = np.nonzero(keep)[0]
    idx = idx[np.argsort(-zt[idx].mean(1))]
    cols = np.clip(C * shade[:, None] * 255, 0, 255).astype(np.uint8)
    for t in idx:
        d.polygon([(uu[t, 0], vv[t, 0]), (uu[t, 1], vv[t, 1]), (uu[t, 2], vv[t, 2])],
                  fill=tuple(int(c) for c in cols[t]))
    return img


def _init_worker():
    links, joints, vis, col = load_assets()
    _G.update(links=links, joints=joints, vis=vis,
              traces={s: json.loads((SRC / f"trace_{s}.json").read_text(encoding="utf-8"))
                      for s in SIDES})


def _render_job(job):
    side, i = job
    tr = _G["traces"][side]
    f = tr["frames"][i]
    pose = frame_pose(_G["links"], _G["joints"], tr, f)
    V, F, C = vc.world_tris(_G["vis"], pose)
    for view, (w, h) in VIEWS.items():
        eye, tgt, fov = cameras(tr, f, view)
        img = render_frame(V, F, C, eye, tgt, w, h, fov)
        img.save(SRC / "frames" / f"{side}_{view}" / f"{i:05d}.jpg", quality=93)
    return i


def render(procs=30):
    t0 = time.monotonic()
    jobs = []
    for side in SIDES:
        n = len(json.loads((SRC / f"trace_{side}.json").read_text())["frames"])
        for view in VIEWS:
            (SRC / "frames" / f"{side}_{view}").mkdir(parents=True, exist_ok=True)
        jobs += [(side, i) for i in range(n)]
    with mp.get_context("fork").Pool(procs, initializer=_init_worker) as pool:
        done = 0
        for _ in pool.imap_unordered(_render_job, jobs, chunksize=8):
            done += 1
            if done % 500 == 0:
                print(f"  {done}/{len(jobs)} {time.monotonic() - t0:.0f}s", flush=True)
    wall = time.monotonic() - t0
    for side in SIDES:
        for view in VIEWS:
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", "50", "-i",
                            str(SRC / "frames" / f"{side}_{view}" / "%05d.jpg"),
                            "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p",
                            str(SRC / f"raw_{side}_{view}.mp4")], check=True)
    info = {"render_wall_s": round(wall, 1), "procs": procs, "frames": len(jobs),
            "views_per_frame": len(VIEWS),
            "cpu_s_estimate": round(wall * procs, 0)}
    (SRC / "d435_render_cost.json").write_text(json.dumps(info, indent=1))
    print(info)


# ------------------------------------------------------------- 합성 ---------- #
def read_raw(side, view):
    w, h = VIEWS[view]
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(SRC / f"raw_{side}_{view}.mp4"),
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    out = []
    while True:
        buf = proc.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        out.append(np.frombuffer(buf, np.uint8).reshape(h, w, 3))
    proc.wait()
    return out


def footer(img, meta, extra=""):
    d = ImageDraw.Draw(img)
    text = (f"Isaac Lab · Newton/MJWarp 새 시뮬레이션(D435, D430 P 조건) · env {meta['env']} · 시드 "
            f"20261119 · R0clip {meta['sha'][:8]} · pose1 + 킥 OFF · 손 자르기 ON · 외형 = g1.usd 시각 "
            f"메시(기록된 관절각으로 FK) · GF 경보 미사용 {extra}")
    d.rectangle((0, cv.H - 34, cv.W, cv.H), fill=(0, 0, 0))
    d.text((12, cv.H - 30), text, font=cv.font(17), fill=(200, 205, 212))


def compose_side(side, raws, meta, path, order=None, notes=None, w=None):
    own = w is None
    if own:
        w = cv.writer(path)
    side_kr = "왼쪽" if side.side == "left" else "오른쪽"
    order = order if order is not None else list(range(len(side.frames)))
    for n, i in enumerate(order):
        img = Image.new("RGB", (cv.W, cv.H), cv.BG)
        x = 0
        for view in VIEWS:
            img.paste(Image.fromarray(raws[view][i]), (x, 0))
            cv.label(img, (x + 10, 10), f"{VIEW_KR[view]}" + (f" · {side_kr} 회피"
                                                                if view == "front" else ""),
                     size=20)
            x += VIEWS[view][0]
        if notes and notes[n]:
            cv.label(img, (10, 56), notes[n], size=24)
        cv.draw_panel(img, (0, cv.VH, cv.W, cv.H - 34), side, i)
        footer(img, meta)
        w.stdin.write(np.asarray(img).tobytes())
    if own:
        w.stdin.close()
        if w.wait() != 0:
            raise SystemExit(f"ffmpeg 실패: {path}")


def compose_comparison(sides, fronts, meta, path):
    w = cv.writer(path)
    n_frames = min(len(s.frames) for s in sides)
    for i in range(n_frames):
        img = Image.new("RGB", (cv.W, cv.H), cv.BG)
        for k, s in enumerate(sides):
            img.paste(Image.fromarray(fronts[s.side][i]), (k * cv.VW + 80, 0))
            cv.label(img, (k * cv.VW + 90, 10),
                     f"{'왼쪽' if s.side == 'left' else '오른쪽'} 회피 · 정면 (고정 카메라)", size=20)
            cv.draw_panel(img, (k * cv.VW, cv.VH, (k + 1) * cv.VW, cv.H - 34), s, i,
                          compact=True)
        ImageDraw.Draw(img).line((cv.VW, 0, cv.VW, cv.H - 34), fill=(0, 0, 0), width=4)
        footer(img, meta, "· 같은 시간축")
        w.stdin.write(np.asarray(img).tobytes())
    w.stdin.close()
    if w.wait() != 0:
        raise SystemExit(f"ffmpeg 실패: {path}")


def summary_plan(side_kr):
    def idx(t):
        return int(round(t * cv.FPS)) - 1
    order, notes = [], []
    for i in range(idx(2.0), idx(8.5) + 1):
        order.append(i)
        notes.append(f"{side_kr} 회피 요약 1/4 · 실시간 2.0~8.5 s")
    for i in range(idx(3.0), idx(4.6) + 1):
        order += [i] * 4
        notes += [f"{side_kr} 요약 2/4 · 회피 0.25배속 (같은 프레임 반복, 보간 없음)"] * 4
    for i in range(idx(4.5), idx(5.5) + 1):
        order += [i] * 4
        notes += [f"{side_kr} 요약 3/4 · 명령 해제 뒤 제동 0.25배속 (프레임 반복)"] * 4
    for i in range(idx(33.5), idx(34.5) + 1):
        order.append(i)
        notes.append(f"{side_kr} 요약 4/4 · 마지막 1초 (8.5~33.5 s 생략)")
    return order, notes


def compose():
    run = json.loads((SRC / "f4_video_d435_P.json").read_text(encoding="utf-8"))
    sides = [cv.Side(SRC, s, run) for s in SIDES]
    meta = {"env": sides[0].trace["env"], "sha": run["setup"]["checkpoint_sha256"]}
    targets = {"left": OUT_DIR / "g1_realbody_stand_dodge_left.mp4",
               "right": OUT_DIR / "g1_realbody_stand_dodge_right.mp4",
               "cmp": OUT_DIR / "g1_realbody_comparison.mp4",
               "sum": OUT_DIR / "g1_realbody_summary.mp4"}
    for p in targets.values():
        if p.exists():
            raise SystemExit(f"덮어쓰지 않는다: {p}")
    raws = {s: {v: read_raw(s, v) for v in VIEWS} for s in SIDES}
    for s in sides:
        assert all(len(raws[s.side][v]) == len(s.frames) for v in VIEWS)
        print("[d435]", targets[s.side], flush=True)
        compose_side(s, raws[s.side], meta, targets[s.side])
    print("[d435]", targets["cmp"], flush=True)
    compose_comparison(sides, {s: raws[s]["front"] for s in SIDES}, meta, targets["cmp"])
    print("[d435]", targets["sum"], flush=True)
    w = cv.writer(targets["sum"])
    for s in sides:
        order, notes = summary_plan("왼쪽" if s.side == "left" else "오른쪽")
        compose_side(s, raws[s.side], meta, None, order, notes, w=w)
    w.stdin.close()
    if w.wait() != 0:
        raise SystemExit("ffmpeg 실패: summary")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    {"check": check, "render": render, "compose": compose}[cmd]()
