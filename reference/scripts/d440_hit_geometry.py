"""D440 ③ - '0.22 m 이동 = 회피 성공'인가? 실제 충돌 형상 · 공 경로 · R0clip 실제 회피 궤적으로 **운동학 피격**을 잰다 (CPU만).

모형 `[확실: 정의]`
- 로봇: D435 기록(env 366, R0clip · pose1 · 킥 OFF, STAND→DODGE 좌/우)의 프레임별 몸통 자세 + 관절 37개를
  g1.usd FK로 펼친다(D435에서 시뮬레이터와 ≤ 6.2e-6 m 일치). 충돌 형상 = USD 충돌 메시 32개의 **볼록 껍질**
  (`physics:approximation = convexHull`; MuJoCo/MJWarp도 메시 충돌을 볼록 껍질로 한다). 프레임 사이(20 ms)는
  거리를 선형 보간한다.
- 공: 반지름 0.12 m 구, f3 환경 `_launch`와 같은 궤적(머리 요 기준 방위 b · 6 m · 10 m/s · 같은 높이로 돌아오는 포물선 ·
  조준 = 발사 순간 몸통 + 머리 요 기준 좌우 dy, 높이 몸통+0.147 m). 일치 결합: dy의 부호 = b의 부호.
- 피격: 공 중심과 어느 껍질 사이 거리 < 0.12 m (접촉 여유 0, D433 설정). 공은 로봇에 반응하지 않는다(운동학).
- 시간: 명령 계단 = 기록의 3.0 s. 경보 선행 L = 명령 작동 시작 → 공이 조준점에 닿을 예정 시각.
  L3 규칙: b > 0 → 오른쪽(right 기록), b < 0 → 왼쪽, b = 0 → 왼쪽.

한계 `[확실]`: 기록 한 환경(366) · 기본 토크 한계(300 N·m, D435) 궤적 · 운동학(맞은 뒤 반응 없음) · 공 회전·공기 없음.

    CUDA_VISIBLE_DEVICES= env -u PYTHONPATH ~/miniforge3/envs/isaac_env/bin/python scripts/d440_hit_geometry.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d434_g1_visual_check as vc    # noqa: E402
import f1_logic as f1                # noqa: E402
import f3_logic as f3                # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports/d440"
R_BALL = f1.BALL_RADIUS_M
SPEED, DIST = 10.0, 6.0
FLIGHT = f3.flight_time(SPEED, DIST)
G = 9.81
T_CMD = 3.0
BEARINGS = (-25.0, -12.5, 0.0, 12.5, 25.0)
AIMS = (0.10, 0.15, 0.20)
LEADS = tuple(round(0.02 * i, 2) for i in range(0, 31))      # 0.00 ~ 0.60 s
DT_BALL = 0.001


from f4_hit_geometry import hull_distance, point_triangle_distance  # noqa: E402,F401


# ------------------------------------------------------------ 로봇 --------- #
def load_hulls():
    from scipy.spatial import ConvexHull

    links, joints, _, cols = vc.load_usd()
    hulls = []
    for link, ms in cols.items():
        for m in ms:
            P = (m["rel"] @ np.c_[m["pts"], np.ones(len(m["pts"]))].T).T[:, :3]
            h = ConvexHull(P)
            hulls.append({"link": link, "pts": P, "eq": h.equations, "simp": h.simplices})
    return links, joints, hulls


def world_hulls(pose, hulls):
    out = []
    for h in hulls:
        M = pose[h["link"]]
        R, t = M[:3, :3], M[:3, 3]
        n = h["eq"][:, :3] @ R.T
        d = h["eq"][:, 3] - n @ t
        P = h["pts"] @ R.T + t
        out.append({"link": h["link"], "eq": np.c_[n, d], "tv": P[h["simp"]],
                    "c": P.mean(0), "rad": float(np.linalg.norm(P - P.mean(0), axis=1).max())})
    return out


def frame_pose(links, joints, t, f):
    x, y, z, w = f["root_quat_xyzw"]
    return vc.fk(links, joints, vc.T(vc.quat_wxyz_to_R(w, x, y, z), np.array(f["root_pos_w"])),
                 dict(zip(t["joint_names"], f["joint_pos"])))


def min_dist(p, wh):
    best, link = 1e9, None
    for h in wh:
        if np.linalg.norm(p - h["c"]) - h["rad"] > best:
            continue
        d = hull_distance(p, h["eq"], h["tv"], lower_bound_beyond=0.3)   # 하한 0.3 > 반지름 0.12
        if d < best:
            best, link = d, h["link"]
    return best, link


# ------------------------------------------------------------ 공 ----------- #
def ball_path(state_at_launch, b, dy, t_launch):
    root = np.array(state_at_launch["root"])
    yaw = state_at_launch["head_yaw"]
    ax = root[0] - dy * math.sin(yaw)
    ay = root[1] + dy * math.cos(yaw)
    az = root[2] + f1.HIT_COLLIDERS[0]["centre_z"]
    lx, ly = f1.launch_offset_world(b, yaw, DIST)
    vx, vy = f1.launch_velocity_world(b, SPEED, yaw)
    p0 = np.array([ax + lx, ay + ly, az])
    v0 = np.array([vx, vy, 0.5 * G * FLIGHT])

    def at(t):
        s = t - t_launch
        return p0 + v0 * s + np.array([0.0, 0.0, -0.5 * G * s * s])
    return at


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-only", action="store_true",
                    help="D440 ①의 GF 재생 클립마다 (방위, 조준, 실제 경보 선행)으로 운동학 피격만 잰다")
    ap.add_argument("--aims", default=",".join(str(a) for a in AIMS))
    ap.add_argument("--out-name", default="hit_geometry.json")
    ap.add_argument("--bearings", default=",".join(str(b) for b in BEARINGS),
                    help="D442: D441 방위로 필요 선행을 잴 때. 정면 띠(|b| < 5°)는 조준 부호 둘 다")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    links, joints, hulls = load_hulls()
    traces = {s: json.loads((ROOT / f"reports/video_d435/trace_{s}.json").read_text(encoding="utf-8"))
              for s in ("left", "right")}
    cache = {}

    def geom(side, i):
        key = (side, i)
        if key not in cache:
            t = traces[side]
            cache[key] = world_hulls(frame_pose(links, joints, t, t["frames"][i]), hulls)
        return cache[key]

    def state(side, tt):
        t = traces[side]
        fr = t["frames"]
        i = int(np.argmin([abs(f["t_s"] - tt) for f in fr]))
        pose = frame_pose(links, joints, t, fr[i])
        fwd = pose["head_link"][:3, 0]
        return {"root": fr[i]["root_pos_w"], "head_yaw": math.atan2(fwd[1], fwd[0]),
                "pelvis_y_axis": pose["pelvis"][:3, 1].tolist()}

    def lateral(side, tt):
        t = traces[side]
        fr = t["frames"]
        i = int(np.argmin([abs(f["t_s"] - tt) for f in fr]))
        return float(fr[i]["lateral_from_start_m"])

    def simulate(side, b, dy, lead, t_cmd=T_CMD):
        t = traces[side]
        fr = t["frames"]
        ts = np.array([f["t_s"] for f in fr])
        t_arr = t_cmd + lead
        t_launch = t_arr - FLIGHT
        st = state(side, t_launch)
        path = ball_path(st, b, dy, t_launch)
        root = np.array(st["root"])
        best = (1e9, None, None)
        tt = t_launch
        while tt < t_arr + 0.35:
            p = path(tt)
            if p[2] < R_BALL:
                break
            if np.linalg.norm(p[:2] - root[:2]) < 1.2:
                i = int(np.searchsorted(ts, tt)) - 1
                i = max(0, min(i, len(ts) - 2))
                a = (tt - ts[i]) / (ts[i + 1] - ts[i])
                d0, l0 = min_dist(p, geom(side, i))
                d1, _ = min_dist(p, geom(side, i + 1))
                d = (1 - a) * d0 + a * d1
                if d < best[0]:
                    best = (d, l0, tt)
                if d < R_BALL:
                    return {"hit": True, "link": l0, "t_hit_minus_arrival_s": round(tt - t_arr, 4),
                            "min_gap_m": round(d - R_BALL, 4),
                            "lateral_at_arrival_m": lateral(side, t_arr)}
            tt += DT_BALL
        return {"hit": False, "min_gap_m": round(best[0] - R_BALL, 4), "closest_link": best[1],
                "lateral_at_arrival_m": lateral(side, t_arr)}

    if args.replay_only:
        rep = json.loads((OUT / "gf_replay_e1.json").read_text(encoding="utf-8"))
        res = {"source": "reports/d440/gf_replay_e1.json", "by_candidate": {}}
        for c, v in rep["by_candidate"].items():
            rows = []
            for r in v["rows"]:
                b, dy = float(r["bearing_deg"]), float(r["aim_dy_m"])
                side = "right" if b > 0 else "left"            # L3 (D438): 공 반대쪽, 정면은 왼쪽
                if not r["alarm_in_time"]:
                    rows.append({"bearing_deg": b, "aim_dy_m": dy, "lead_s": None, "hit": True,
                                 "why": "경보 없음 또는 충돌 뒤 경보 → 피격으로 센다 (규칙 5)"})
                    continue
                L = round(float(r["alarm_remaining_s"]), 2)
                rows.append({"bearing_deg": b, "aim_dy_m": dy, "lead_s": L, "dodge": side,
                             **simulate(side, b, dy, L)})
            k = sum(1 for x in rows if not x["hit"])
            res["by_candidate"][c] = {"clips": len(rows), "kinematic_avoid": k, "rate": k / len(rows),
                                      "rows": rows}
            print(c, "운동학 회피", k, "/", len(rows), flush=True)
        (OUT / "replay_kinematic.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
        return
    out = {"model": __doc__.split("모형")[1].split("한계")[0].strip(),
           "limits": __doc__.split("한계")[1].split("CUDA")[0].strip(),
           "ball_radius_m": R_BALL, "flight_s": FLIGHT, "leads_s": list(LEADS), "cases": []}
    # 검증 1: 서 있는 로봇(명령 전 구간에서 도착) - 조준 오프셋별 피격 (D236 ④와 비교)
    stand = []
    for dyv in (0.0, 0.10, 0.15, 0.20, 0.25, 0.28, 0.31, 0.34, 0.37, 0.40, 0.45):
        for b in (0.0, 25.0, -25.0):
            r = simulate("left", b, dyv if b >= 0 else -dyv, lead=-1.5)     # 도착 1.5 s 전에는 명령 없음
            stand.append({"bearing": b, "dy": dyv, **r})
    out["standing_offset_sweep"] = stand
    print("서 있기:", [(s["bearing"], s["dy"], s["hit"]) for s in stand if s["bearing"] == 0.0], flush=True)
    for b in [float(x) for x in args.bearings.split(",")]:
        for dyv in [float(x) for x in args.aims.split(",")]:
            signs = ((1.0,) if dyv == 0.0 else
                     (1.0, -1.0) if abs(b) < 5.0 else ((1.0,) if b > 0 else (-1.0,)))
            for sg in signs:
                dy = sg * dyv
                l3 = "right" if b > 0 else "left"
                wrong = "left" if l3 == "right" else "right"
                for mode, side in (("L3", l3), ("wrong_side", wrong)):
                    rows = [{"lead_s": L, **simulate(side, b, dy, L)} for L in LEADS]
                    # 필요 선행: 이 값 이상의 모든 격자에서 피격 없음 (clearing_offset 규칙과 같다)
                    need = None
                    for i in range(len(rows)):
                        if all(not r["hit"] for r in rows[i:]):
                            need = rows[i]["lead_s"]
                            break
                    case = {"bearing_deg": b, "aim_dy_m": dy, "mode": mode, "dodge": side,
                            "lead_needed_s": need,
                            "lateral_at_arrival_for_needed_m": (None if need is None else
                                                                next(r["lateral_at_arrival_m"] for r in rows
                                                                     if r["lead_s"] == need)),
                            "rows": rows}
                    out["cases"].append(case)
                    print(f"b={b:+5.1f} dy={dy:+.2f} {mode:10s} {side:5s} 필요 선행 {need} "
                          f"(도착 때 횡변위 {case['lateral_at_arrival_for_needed_m']})", flush=True)
    (OUT / args.out_name).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
