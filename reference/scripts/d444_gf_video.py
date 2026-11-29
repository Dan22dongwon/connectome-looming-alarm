"""D444 E - GF → G1 물리 폐루프 영상 (CPU 렌더, **D443 실행 기록만** 사용 · 영상 제작용).

기록에 있는 것만 그린다 `[확실]`: 몸통 위치·자세 + 관절 37개(정책 스텝 50 Hz) → g1.usd 시각 메시 FK(D434·D435 검증),
공 위치(50 Hz) → 반지름 0.12 m 구, GF 경보 점수·래치·쪽, L4 명령 vy, 공 거른 접촉 센서. 보간·평활 없음.
**없는 것**: RTX 머리 카메라 프레임 · GF 좌·우 세포 출력 (D443은 저장하지 않았다) → 화면에 '미기록'으로 적는다.
슬로모션은 같은 프레임을 4번 반복한다(새 프레임을 만들지 않는다).

사례 선택 규칙 (영상을 보기 전에 고정): D443 조준 0.15 · 오른쪽 접근 공 가운데 **NO-DODGE 피격 · G0 피격 · G1sym 회피**인
환경 번호가 가장 작은 공 하나 → 같은 공의 세 결과. 같은 규칙으로 왼쪽 접근 · G0·G1sym 모두 회피인 공 하나(성공 예).

    env -u PYTHONPATH CUDA_VISIBLE_DEVICES= ~/miniforge3/envs/isaac_env/bin/python scripts/d444_gf_video.py
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d431_compose_video as cv              # noqa: E402
import d434_g1_visual_check as vc            # noqa: E402
import d435_realbody_video as rb             # noqa: E402
import f4_v3_plan as vp                      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "reports/d443/pilot_main.json"
SUM = ROOT / "reports/d443/pilot_summary_main.json"
WORK = ROOT / "reports/d444/video"
OUT = Path.home() / "robot_videos"
W, H = 960, 600
BALL_R = 0.12
_G = {}


def select_cases(summary, raw):
    rows = [r for r in summary["rows"] if r.get("has_ball")]
    by = {(r["block"], r["env"]): r for r in rows}
    cases = {}
    for side, want in (("right", ("hit", "hit", "avoid")), ("left", (None, "avoid", "avoid"))):
        for e in range(32):
            g0, g1 = by.get(("gf_G0_0.15", e)), by.get(("gf_G1sym_0.15", e))
            if not g0 or not g1 or g0["side"] != side:
                continue
            ok = (want[1] == ("hit" if g0["hit"] else "avoid")) and (want[2] == ("hit" if g1["hit"] else "avoid"))
            if ok:
                cases[side] = e
                break
    gate = {r["env"]: r for r in summary["rows"] if r["block"] == "gate_aim0.15"}
    return cases, gate


def episode_file(raw, block, env):
    b = [x for x in raw["blocks"] if x["name"] == block][0]
    for ep in b["episodes"]:
        if ep["plan"][env] is not None:
            return ep, b
    raise KeyError(block)


def ico(r, n=2):
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(n):
        mid, F2 = {}, []

        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                p = V[a] + V[b]
                V.append(p / np.linalg.norm(p))
                mid[k] = len(V) - 1
            return mid[k]
        for a, b, c in F:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            F2 += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = F2
    return np.array(V) * r, np.array(F)


BV, BF = ico(BALL_R)


def _init():
    links, joints, vis, _ = rb.load_assets()
    _G.update(links=links, joints=joints, vis=vis, raw=json.loads(RUN.read_text(encoding="utf-8")))


def _job(job):
    key, fi, path, env, eye, tgt, hit_after = job
    rec = _G.setdefault(("rec", path), dict(np.load(ROOT / path)))
    names = _G["raw"]["joint_names"]
    x, y, z, w = rec["root_quat"][fi, env]
    pose = vc.fk(_G["links"], _G["joints"], vc.T(vc.quat_wxyz_to_R(w, x, y, z), rec["root_pos"][fi, env].astype(float)),
                 dict(zip(names, rec["joint_pos"][fi, env].astype(float))))
    V, F, C = vc.world_tris(_G["vis"], pose)
    bp = rec["ball_pos"][fi, env].astype(float)
    if bp[2] > -1.0:                                   # 바닥 아래에 치운 공은 그리지 않는다
        col = (0.95, 0.25, 0.2) if hit_after else (0.95, 0.55, 0.15)
        V = np.vstack([V, BV + bp])
        F = np.vstack([F, BF + (len(V) - len(BV))])
        C = np.vstack([C, np.tile(col, (len(BF), 1))])
    img = rb.render_frame(V, F, C, np.array(eye), np.array(tgt), W, H, 48.0)
    img.save(WORK / key / f"{fi:05d}.jpg", quality=92)
    return fi


def overlay(img, rec, env, fi, meta):
    """오른쪽 정보판: 기록값만 그린다."""
    T = rec["alarm"].shape[0]
    t = (np.arange(T) + 1) * vp.POLICY_DT_S
    pw = 420
    out = Image.new("RGB", (img.width + pw, img.height), (20, 22, 26))
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    f = cv.font(22) if hasattr(cv, "font") else None
    x0 = img.width + 16
    lines = [meta["title"], f"시뮬레이션 시각 {t[fi]:.2f} s",
             f"공 발사 {meta['t_launch']:.2f} s · 조준점 도착 {meta['t_arrive']:.2f} s"]
    if meta["kind"] == "gf":
        lines.append(f"GF 경보 {'켜짐' if rec['alarm'][fi, env] > 0.5 else '꺼짐'} · 첫 경보 "
                     f"{meta['t_alarm']:.2f} s (선행 {meta['lead']:.2f} s)" if meta["t_alarm"] else "GF 경보 없음")
        lines.append(f"L4 명령 vy {rec['cmd_vy'][fi, env]:+.1f} m/s")
    else:
        lines.append("NO-DODGE: GF 미사용 · 명령 0")
    hit_now = rec["hit"][fi, env] > 0.5
    lines.append(f"물리 접촉(공 거른 센서): {'있음 ●' if hit_now else '없음'}")
    lines.append(f"최종 결과: {meta['result']}")
    y = 14
    for i, s in enumerate(lines):
        d.text((x0, y), s, fill=(255, 210, 120) if i == 0 else (230, 230, 230), font=f)
        y += 30
    # 점수 그래프 (기록값) + 임계
    if meta["kind"] == "gf":
        gx, gy, gw, gh = x0, y + 10, pw - 32, 150
        d.rectangle([gx, gy, gx + gw, gy + gh], outline=(90, 90, 90))
        lo, hi = 0.15, 0.6
        sc = rec["score"][:, env]

        def P(i, v):
            return (gx + gw * i / (T - 1), gy + gh * (1 - (min(max(v, lo), hi) - lo) / (hi - lo)))
        thr = meta["threshold"]
        d.line([P(0, thr), P(T - 1, thr)], fill=(200, 80, 80), width=1)
        d.line([P(i, sc[i]) for i in range(fi + 1)], fill=(120, 200, 255), width=2)
        d.text((gx + 4, gy + 4), f"GF 경보 점수 (기록) · 임계 {thr:.3f}", fill=(180, 180, 180), font=cv.font(16) if hasattr(cv, "font") else None)
        y = gy + gh + 12
    d.text((x0, img.height - 70), "RTX 머리 카메라 프레임 · GF 좌우 세포 출력:\n이 실행에서 저장하지 않아 표시하지 않음",
           fill=(150, 150, 150), font=cv.font(16) if hasattr(cv, "font") else None)
    return out


def main():
    t0 = time.monotonic()
    raw = json.loads(RUN.read_text(encoding="utf-8"))
    summ = json.loads(SUM.read_text(encoding="utf-8"))
    cases, gate = select_cases(summ, raw)
    print("선택", cases, flush=True)
    thr = {k: v["threshold"] for k, v in summ["worker_calibration"].items()}
    jobs, plan = [], []
    # 공 에피소드 줄만 (같은 환경의 무공 줄이 덮어쓰지 않게 - 2026-11-23 결함 수정)
    rows = {(r["block"], r["env"]): r for r in summ["rows"] if r.get("has_ball")}
    for side, env in cases.items():
        trio = ([("gate_aim0.15", "nodo", "NO-DODGE (명령 0)")] if side == "right" else []) + \
               [("gf_G0_0.15", "gf", "GF G0 (등록 해독기)"), ("gf_G1sym_0.15", "gf", "GF G1sym (대칭 해독기)")]
        for block, kind, title in trio:
            ep, b = episode_file(raw, block, env)
            p = ep["plan"][env]
            rec = np.load(ROOT / ep["file"])
            T = rec["alarm"].shape[0]
            r0 = rec["root_pos"][0, env].astype(float)
            x, y, z, w = rec["root_quat"][0, env]
            R = vc.quat_wxyz_to_R(w, x, y, z)
            yaw = math.atan2(R[1, 0], R[0, 0])
            fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
            sgn = 1.0 if p["bearing_deg"] > 0 else -1.0
            eye = r0 - fwd * 2.4 - left * sgn * 1.3 + np.array([0, 0, 1.25])
            tgt = r0 + fwd * 0.5 + np.array([0, 0, 0.35])
            key = f"{side}_{block}"
            (WORK / key).mkdir(parents=True, exist_ok=True)
            hit = rec["hit"][:, env] > 0.5
            first_hit = int(np.argmax(hit)) if hit.any() else None
            for fi in range(T):
                jobs.append((key, fi, ep["file"], env, eye.tolist(), tgt.tolist(),
                             first_hit is not None and fi >= first_hit))
            rr = rows[(block, env)]
            plan.append({"key": key, "side": side, "env": env, "block": block, "kind": kind, "file": ep["file"],
                         "title": title, "t_launch": p["launch_step"] * vp.POLICY_DT_S,
                         "t_arrive": p["launch_step"] * vp.POLICY_DT_S + raw["flight_s"],
                         "t_alarm": rr.get("t_alarm_s"), "lead": rr.get("lead_s"),
                         "threshold": thr.get("G0" if "G0" in block else "G1sym", 0.21),
                         "result": "회피 (접촉 없음)" if not rr["hit"] else f"피격 ({rr.get('t_first_contact_s') or ''} s)",
                         "bearing": p["bearing_deg"], "aim": p["aim_dy_m"], "T": T})
    with mp.get_context("fork").Pool(30, initializer=_init) as pool:
        for i, _ in enumerate(pool.imap_unordered(_job, jobs, chunksize=6)):
            if i % 300 == 0:
                print(f"  {i}/{len(jobs)} {time.monotonic() - t0:.0f}s", flush=True)
    render_s = time.monotonic() - t0
    OUT.mkdir(exist_ok=True)
    outputs = []
    for side in cases:
        items = [p for p in plan if p["side"] == side]
        composed = {}
        for p in items:
            rec = np.load(ROOT / p["file"])
            frames = []
            for fi in range(p["T"]):
                img = Image.open(WORK / p["key"] / f"{fi:05d}.jpg")
                frames.append(overlay(img, rec, p["env"], fi, p))
            composed[p["key"]] = frames
        # 개별 영상: 실시간 6 s + 발사~도착+0.4 s 구간 0.25배속(같은 프레임 4번)
        for p in items:
            frames = composed[p["key"]]
            a = int(p["t_launch"] / vp.POLICY_DT_S) - 5
            b = int((p["t_arrive"] + 0.4) / vp.POLICY_DT_S)
            seq = frames + [fr for fr in frames[a:b] for _ in range(4)]
            name = f"g1_gf_closedloop_{side}_{p['block'].replace('gf_', '').replace('gate_aim0.15', 'nododge').replace('_0.15', '')}.mp4"
            write(seq, OUT / name)
            outputs.append(name)
        # 비교 영상: 세(또는 두) 결과를 세로로 쌓는다
        stack = []
        for fi in list(range(items[0]["T"])) + [i for i in range(int(items[0]["t_launch"] / 0.02) - 5,
                                                               int((items[0]["t_arrive"] + 0.4) / 0.02)) for _ in range(4)]:
            ims = [composed[p["key"]][fi].resize(((W + 420) * 2 // 3, H * 2 // 3)) for p in items]
            canvas = Image.new("RGB", (ims[0].width, sum(i.height for i in ims)))
            yy = 0
            for im in ims:
                canvas.paste(im, (0, yy))
                yy += im.height
            stack.append(canvas)
        name = f"g1_gf_closedloop_{side}_comparison.mp4"
        write(stack, OUT / name)
        outputs.append(name)
    info = {"cases": cases, "plan": plan, "outputs": outputs, "render_wall_s": round(render_s, 1),
            "total_wall_s": round(time.monotonic() - t0, 1), "procs": 30,
            "note": "[확실] D443 기록만 사용. 카메라 프레임·GF 좌우 출력은 미기록이라 그리지 않았다. 슬로모션은 프레임 반복"}
    (ROOT / "reports/d444/video_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=float))
    print(json.dumps({k: info[k] for k in ("cases", "outputs", "render_wall_s", "total_wall_s")}, ensure_ascii=False))


def write(frames, path):
    w, h = frames[0].size
    w, h = w - w % 2, h - h % 2
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", "50", "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                          "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    for fr in frames:
        p.stdin.write(fr.crop((0, 0, w, h)).convert("RGB").tobytes())
    p.stdin.close()
    p.wait()


if __name__ == "__main__":
    main()
