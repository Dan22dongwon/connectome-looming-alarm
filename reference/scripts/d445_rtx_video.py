"""D445 E - RTX 머리 카메라를 넣은 GF 폐루프 영상 (CPU 합성 · **D445 영상 재실행 한 번의 기록만** 사용).

같은 물리 실행에서 기록한 것만 동기화한다 `[확실]`:
몸통·관절 37·공 위치(→ 실제 G1 외형 FK 렌더) · RTX 머리 카메라 RGB(그 스텝 작업자가 받은 프레임과 같은 텐서) ·
작업자 진단의 GF 좌·우 창 발화 **누적 최댓값**(온라인 값) · 해독기 점수 · 경보 래치 · L4 명령 · 공 거른 접촉 센서.
오프라인 재계산 값은 쓰지 않는다(재생 점수가 온라인과 최대 0.05 달라 같은 실행의 신호가 아니다).
원 D443 결과와 다른 사례(환경 0 · G1sym)는 다르다고 화면에 적는다. 슬로모션은 프레임 반복.

    env -u PYTHONPATH CUDA_VISIBLE_DEVICES= ~/miniforge3/envs/isaac_env/bin/python scripts/d445_rtx_video.py
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d431_compose_video as cv              # noqa: E402
import d434_g1_visual_check as vc            # noqa: E402
import d435_realbody_video as rb             # noqa: E402
import d444_gf_video as gv                   # noqa: E402  (공 메시 · 인코더)
import f4_v3_plan as vp                      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "data/derived/d445_video_rtx"
INFO = ROOT / "reports/d445/video_rerun_rtx.json"
SIG = ROOT / "reports/d445/video_signals.json"
WORK = ROOT / "reports/d445/video"
OUT = Path.home() / "robot_videos"
W3, H3 = 720, 620
_G = {}


def _init():
    links, joints, vis, _ = rb.load_assets()
    _G.update(links=links, joints=joints, vis=vis, info=json.loads(INFO.read_text()))


def _job(job):
    key, fi, path, env, eye, tgt, hit_after = job
    rec = _G.setdefault(("rec", path), dict(np.load(ROOT / path)))
    x, y, z, w = rec["root_quat"][fi, env]
    pose = vc.fk(_G["links"], _G["joints"], vc.T(vc.quat_wxyz_to_R(w, x, y, z), rec["root_pos"][fi, env].astype(float)),
                 dict(zip(_G["info"]["joint_names"], rec["joint_pos"][fi, env].astype(float))))
    V, F, C = vc.world_tris(_G["vis"], pose)
    bp = rec["ball_pos"][fi, env].astype(float)
    if bp[2] > -1.0 and np.linalg.norm(bp[:2] - rec["root_pos"][fi, env, :2]) < 20:
        col = (0.95, 0.25, 0.2) if hit_after else (0.95, 0.55, 0.15)
        V = np.vstack([V, gv.BV + bp])
        F = np.vstack([F, gv.BF + (len(V) - len(gv.BV))])
        C = np.vstack([C, np.tile(col, (len(gv.BF), 1))])
    img = rb.render_frame(V, F, C, np.array(eye), np.array(tgt), W3, H3, 50.0)
    img.save(WORK / key / f"{fi:05d}.jpg", quality=92)
    return fi


def compose(base, rec, cam, j, env, fi, meta):
    T = rec["alarm"].shape[0]
    t = (np.arange(T) + 1) * vp.POLICY_DT_S
    out = Image.new("RGB", (W3 + 500, H3), (20, 22, 26))
    out.paste(base, (0, 0))
    d = ImageDraw.Draw(out)
    f18, f16, f14 = cv.font(18), cv.font(16), cv.font(14)
    x0 = W3 + 10
    # RTX 머리 카메라 (기록 RGB, 3배 최근접 확대) + GF 입력 경계(55행)
    rgb = Image.fromarray(cam["rgb"][fi, j]).resize((480, 360), Image.NEAREST)
    dd = ImageDraw.Draw(rgb)
    dd.line([(0, 55 * 3), (480, 55 * 3)], fill=(0, 220, 0), width=2)
    out.paste(rgb, (x0, 8))
    d.text((x0 + 6, 12), "RTX 머리 카메라 (기록 · 초록선 위 = GF 입력)", fill=(20, 20, 20), font=f14)
    y = 376
    alarm = rec["alarm"][fi, env] > 0.5
    lines = [(meta["title"], (255, 210, 120)),
             (f"시뮬레이션 {t[fi]:.2f} s · 발사 {meta['t_launch']:.2f} · 조준점 도착 {meta['t_arrive']:.2f}", (230, 230, 230))]
    if meta["gf"]:
        ta = meta["t_alarm"]
        lines.append((f"GF 경보 {'● 켜짐' if alarm else '꺼짐'}" + (f" · 첫 경보 {ta:.2f} s (선행 {meta['lead']:.2f} s)" if ta else " · 경보 없음"),
                      (255, 120, 120) if alarm else (230, 230, 230)))
        vy = rec["cmd_vy"][fi, env]
        lines.append((f"L4 명령 vy {vy:+.1f} m/s " + ("(왼쪽)" if vy > 0 else "(오른쪽)" if vy < 0 else ""), (230, 230, 230)))
    else:
        lines.append(("NO-DODGE: GF 미사용 · 명령 0", (230, 230, 230)))
    hit = rec["hit"][fi, env] > 0.5
    lines.append((f"공 거른 접촉 센서: {'접촉 ●' if hit else '접촉 없음'} · 최종 {meta['result']}", (255, 120, 120) if hit else (160, 230, 160)))
    if meta.get("note"):
        lines.append((meta["note"], (255, 190, 90)))
    for s, c in lines:
        d.text((x0, y), s, fill=c, font=f16)
        y += 22
    if meta["gf"]:
        # GF 좌·우 (온라인 진단: 창 발화 누적 최댓값) 막대 + 점수 곡선
        L, R = cam["cell_left"][fi, j], cam["cell_right"][fi, j]
        for k, (lab, v) in enumerate((("GF 왼쪽", L), ("GF 오른쪽", R))):
            yy = y + 22 + k * 20
            d.text((x0, yy), lab, fill=(200, 200, 200), font=f14)
            d.rectangle([x0 + 70, yy + 3, x0 + 70 + 140, yy + 15], outline=(90, 90, 90))
            if np.isfinite(v):
                d.rectangle([x0 + 70, yy + 3, x0 + 70 + int(140 * min(v, 12) / 12), yy + 15], fill=(120, 200, 255))
                d.text((x0 + 216, yy), f"{v:.0f}", fill=(200, 200, 200), font=f14)
        gx, gy, gw, gh = x0 + 250, y + 22, 230, 40
        sc = rec["score"][:, env]
        lo, hi = 0.15, 0.6

        def P(i, v):
            return (gx + gw * i / (T - 1), gy + gh * (1 - (min(max(v, lo), hi) - lo) / (hi - lo)))
        d.rectangle([gx, gy, gx + gw, gy + gh], outline=(90, 90, 90))
        d.line([P(0, meta["threshold"]), P(T - 1, meta["threshold"])], fill=(200, 80, 80))
        d.line([P(i, sc[i]) for i in range(fi + 1)], fill=(120, 200, 255), width=2)
        d.text((gx + 2, gy - 18), f"해독기 점수 · 임계 {meta['threshold']:.3f}", fill=(160, 160, 160), font=f14)
        d.text((x0, y + 66), "GF 좌·우 = 온라인 진단(창 발화 누적 최댓값)", fill=(140, 140, 140), font=f14)
    return out


def main():
    t0 = time.monotonic()
    info = json.loads(INFO.read_text())
    sig = json.loads(SIG.read_text())
    WORK.mkdir(parents=True, exist_ok=True)
    thr = {"G0": 0.210976, "G1sym": 0.201467}
    titles = {"gate_aim0.15": "NO-DODGE (명령 0)", "gf_G0_0.15": "GF G0 (등록 해독기)", "gf_G1sym_0.15": "GF G1sym (대칭 해독기)"}
    plan, jobs = [], []
    for blk in info["blocks"]:
        ep = blk["episodes"][0]
        rec = np.load(ROOT / ep["file"])
        for j, env in enumerate(info["save_envs"]):
            p = ep["plan"][env]
            c = sig["cases"][f"{blk['name']}_env{env}"]
            r0 = rec["root_pos"][0, env].astype(float)
            x, y, z, w = rec["root_quat"][0, env]
            R = vc.quat_wxyz_to_R(w, x, y, z)
            yaw = math.atan2(R[1, 0], R[0, 0])
            fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
            sgn = 1.0 if p["bearing_deg"] > 0 else -1.0
            eye = r0 - fwd * 2.4 - left * sgn * 1.3 + np.array([0, 0, 1.25])
            tgt = r0 + fwd * 0.5 + np.array([0, 0, 0.35])
            key = f"env{env}_{blk['name']}"
            (WORK / key).mkdir(parents=True, exist_ok=True)
            hit = rec["hit"][:, env] > 0.5
            fh = int(np.argmax(hit)) if hit.any() else None
            T = rec["alarm"].shape[0]
            jobs += [(key, fi, ep["file"], env, eye.tolist(), tgt.tolist(), fh is not None and fi >= fh) for fi in range(T)]
            rr = c["rerun"]
            note = None
            if c["same_outcome"] is False:
                note = f"원 D443 실행은 {'피격' if c['original_d443']['hit'] else '회피'} - 이 재실행과 다르다"
            plan.append({"key": key, "env": env, "j": j, "block": blk["name"], "file": ep["file"], "T": T,
                         "gf": blk["name"].startswith("gf_"), "title": f"{titles[blk['name']]} · 환경 {env} · 방위 {p['bearing_deg']:+.1f}°",
                         "t_launch": p["launch_step"] * 0.02, "t_arrive": p["launch_step"] * 0.02 + info["flight_s"],
                         "t_alarm": rr["t_alarm_s"], "lead": rr["lead_s"],
                         "threshold": thr.get(blk["name"].split("_")[1], 0.21) if blk["name"].startswith("gf_") else None,
                         "result": "피격" if rr["hit"] else "회피", "note": note})
    with mp.get_context("fork").Pool(30, initializer=_init) as pool:
        list(pool.imap_unordered(_job, jobs, chunksize=6))
    render_s = time.monotonic() - t0
    OUT.mkdir(exist_ok=True)
    outputs = []
    for env in info["save_envs"]:
        items = [p for p in plan if p["env"] == env and (env == 17 or p["gf"])]
        comp = {}
        for p in items:
            rec = np.load(ROOT / p["file"])
            cam = np.load(DIR / f"{p['block']}_ep0_camera.npz")
            comp[p["key"]] = [compose(Image.open(WORK / p["key"] / f"{fi:05d}.jpg"), rec, cam, p["j"], env, fi, p)
                              for fi in range(p["T"])]
        a = int(items[0]["t_launch"] / 0.02) - 5
        b = int((items[0]["t_arrive"] + 0.4) / 0.02)
        for p in items:
            fr = comp[p["key"]]
            seq = fr + [x for x in fr[a:b] for _ in range(4)]
            tag = {"gate_aim0.15": "nododge", "gf_G0_0.15": "G0", "gf_G1sym_0.15": "G1sym"}[p["block"]]
            name = f"g1_gf_rtx_env{env}_{tag}.mp4"
            gv.write(seq, OUT / name)
            outputs.append(name)
        idx = list(range(items[0]["T"])) + [i for i in range(a, b) for _ in range(4)]
        stack = []
        for i in idx:
            ims = [comp[p["key"]][i].resize((comp[p["key"]][i].width * 2 // 3, comp[p["key"]][i].height * 2 // 3)) for p in items]
            cvs = Image.new("RGB", (ims[0].width, sum(m.height for m in ims)))
            yy = 0
            for m in ims:
                cvs.paste(m, (0, yy))
                yy += m.height
            stack.append(cvs)
        name = f"g1_gf_rtx_env{env}_comparison.mp4"
        gv.write(stack, OUT / name)
        outputs.append(name)
    meta = {"outputs": outputs, "plan": plan, "render_wall_s": round(render_s, 1), "total_wall_s": round(time.monotonic() - t0, 1)}
    (ROOT / "reports/d445/rtx_video_info.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=float))
    print(json.dumps({k: meta[k] for k in ("outputs", "render_wall_s", "total_wall_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
