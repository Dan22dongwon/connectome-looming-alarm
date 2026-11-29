"""D439 ③ - 카메라 → 몸통(base) 방위 변환을 **전체 3D FK**로 검증한다 (CPU만).

L3의 단순 규칙 `base 방위 = 카메라 방위 + torso_joint`(scripts/f4_gf_control.py)가
실제 기하(머리 자세 전체 · 카메라 장착 오프셋 · 피치 보정 · 몸통 기울기 · 시차)와 얼마나 다른지 잰다.

    CUDA_VISIBLE_DEVICES= env -u PYTHONPATH ~/miniforge3/envs/isaac_env/bin/python scripts/d439_camera_fk.py

정의 `[확실]`
- 카메라 자세 = head_link 자세 ⊗ (0.08, 0, 0.05) 오프셋, 방향 = head_link ⊗ pitch_correction(c) (D96 · f3_capture)
- 카메라 방위 = 화면 가로 좌표가 가리키는 각 = atan(y_c / x_c) (x 앞 · y 왼쪽, 왼쪽 +)
  → 화면 열 u = cx − fx · y_c / x_c 와 같은 양이다
- 몸통 방위 = 골반(pelvis) **요만 남긴** 좌표계에서 본 방위. 속도 명령 (vx, vy, yaw)이 이 좌표계다
  (Isaac Lab UniformVelocityCommand - base 요 좌표) `[확실]`
- 공 위치 = 골반 요 기준 방위 b ∈ [−30°, 30°] · 수평 거리 r ∈ {1, 2, 3, 4, 6} m · 높이 = 몸통 중심(골반 + 0.147 m)

입력(읽기만): reports/f4_sds_P_val20261119.json(512환경 0 s · 34.5 s) · reports/video_d435/trace_*.json(env 366)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d434_g1_visual_check as vc   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports/d439"
CAM_OFFSET = np.array([0.08, 0.0, 0.05])
BALL_Z_ABOVE_ROOT = 0.147            # [확실] f1_logic.HIT_COLLIDERS[0].centre_z (발사 높이)
BEARINGS = np.arange(-30.0, 30.01, 1.0)
RANGES = (1.0, 2.0, 3.0, 4.0, 6.0)
CORRECTIONS = (-4.0, -3.4, -2.7, -2.0, -1.0)
FRONTAL_DEG = 5.0                    # [확실] f3_logic.FRONTAL_BEARING_DEG


def R_y(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def R_z(rad):
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def correction_R(c_deg):
    """f1.pitch_correction_quat(c) = +Y 둘레 −c 회전 (전방축을 c만큼 든다)."""
    return R_y(-c_deg)


def frame_errors(links, joints, root_pos, root_xyzw, qmap, c_deg):
    x, y, z, w = root_xyzw
    pose = vc.fk(links, joints, vc.T(vc.quat_wxyz_to_R(w, x, y, z), np.array(root_pos)), qmap)
    Hh = pose["head_link"]
    cam_p = Hh[:3, 3] + Hh[:3, :3] @ CAM_OFFSET
    cam_R = Hh[:3, :3] @ correction_R(c_deg)
    P = pose["pelvis"]
    fwd = P[:3, 0]
    yaw = math.atan2(fwd[1], fwd[0])
    base_R = R_z(yaw)
    base_p = P[:3, 3]
    torso = float(qmap["torso_joint"])
    out = []
    for r in RANGES:
        for b in BEARINGS:
            pb = np.array([r * math.cos(math.radians(b)), r * math.sin(math.radians(b)), BALL_Z_ABOVE_ROOT])
            pw = base_p + base_R @ pb
            pc = cam_R.T @ (pw - cam_p)
            if pc[0] <= 0.05:
                continue
            az_cam = math.degrees(math.atan(pc[1] / pc[0]))
            simple = az_cam + math.degrees(torso)
            # 시차만: 카메라 위치에서 몸통 요 좌표로 본 방위 (회전 효과를 뺀 값)
            pv = base_R.T @ (pw - cam_p)
            az_parallax = math.degrees(math.atan2(pv[1], pv[0]))
            out.append((r, b, az_cam, simple, az_parallax, torso))
    return out


def summarise(rows):
    a = np.array(rows)
    r, b, az_cam, simple, az_par = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]
    err = simple - b
    res = {"n": int(len(a)),
           "simple_minus_true_deg": _d(err),
           "simple_minus_true_abs_by_range_m": {f"{rr:g}": _d(np.abs(err[r == rr])) for rr in RANGES},
           "parallax_only_minus_true_deg_by_range_m": {
               f"{rr:g}": _d(az_par[r == rr] - b[r == rr]) for rr in RANGES}}
    outside = np.abs(b) >= FRONTAL_DEG
    wrong = outside & (np.sign(simple) != np.sign(b))
    res["side_disagree_outside_frontal"] = {"count": int(wrong.sum()), "of": int(outside.sum())}
    inside = ~outside & (b != 0)
    wrong_in = inside & (np.sign(simple) != np.sign(b))
    res["side_disagree_inside_frontal"] = {"count": int(wrong_in.sum()), "of": int(inside.sum()),
                                           "max_abs_true_bearing_deg": (float(np.abs(b[wrong_in]).max())
                                                                        if wrong_in.any() else None)}
    # 카메라 방위만 쓰고 허리 보정을 안 했을 때
    raw_wrong = outside & (np.sign(az_cam) != np.sign(b))
    res["side_disagree_outside_frontal_no_torso_term"] = {"count": int(raw_wrong.sum()), "of": int(outside.sum())}
    res["camera_only_minus_true_deg"] = _d(az_cam - b)
    return res


def _d(v):
    v = np.asarray(v, float)
    if v.size == 0:
        return None
    return {"n": int(v.size), "median": float(np.median(v)), "p05": float(np.percentile(v, 5)),
            "p95": float(np.percentile(v, 95)), "min": float(v.min()), "max": float(v.max()),
            "max_abs": float(np.abs(v).max())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    links, joints, _, _ = vc.load_usd()
    P = json.loads((ROOT / "reports/f4_sds_P_val20261119.json").read_text(encoding="utf-8"))
    out = {"definition": __doc__.split("정의")[1].split("입력")[0].strip(),
           "rule_under_test": "base_az = camera_az + deg(torso_joint) (scripts/f4_gf_control.py:camera_to_base_azimuth_deg)",
           "by_correction": {}}
    sets = {}
    for side in ("left", "right"):
        for tag in ("post_reset", "end"):
            s = P["sds"][side]["snapshot"][tag]
            sets[f"snap512_{side}_{tag}"] = [
                (s["root"][e]["pos"], s["root"][e]["quat"], dict(zip(s["joint_names"], s["joint_pos"][e])))
                for e in range(0, len(s["joint_pos"]), 8)]          # 64환경 (8칸마다)
        t = json.loads((ROOT / f"reports/video_d435/trace_{side}.json").read_text(encoding="utf-8"))
        for win, (a, b) in {"PRE": (0, 3), "DRIVE": (3, 4.5), "REC": (4.5, 7.5)}.items():
            sets[f"env366_{side}_{win}"] = [
                (f["root_pos_w"], f["root_quat_xyzw"], dict(zip(t["joint_names"], f["joint_pos"])))
                for f in t["frames"] if a < f["t_s"] <= b][::2]
    torso_stats = {k: _d([math.degrees(q["torso_joint"]) for _, _, q in v]) for k, v in sets.items()}
    out["torso_joint_deg"] = torso_stats
    for c in CORRECTIONS:
        out["by_correction"][f"{c:+.1f}"] = {}
        for k, frames in sets.items():
            rows = []
            for rp, rq, qm in frames:
                rows.extend(frame_errors(links, joints, rp, rq, qm, c))
            out["by_correction"][f"{c:+.1f}"][k] = summarise(rows)
    worst = max(v["simple_minus_true_deg"]["max_abs"] for c in out["by_correction"].values() for v in c.values())
    out["verdict"] = {
        "worst_abs_error_deg_all": worst,
        "worst_side_disagree_outside_frontal": max(
            v["side_disagree_outside_frontal"]["count"] for c in out["by_correction"].values() for v in c.values()),
        "note": "[확실] 위 수치는 기록된 관절각의 FK 계산이다(시뮬레이터 카메라 영상이 아니다)"}
    (OUT / "camera_fk_d439.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    c = out["by_correction"]["-2.7"]
    for k, v in c.items():
        e = v["simple_minus_true_deg"]
        print(f"{k:26s} torso {torso_stats[k]['median']:+.2f}° | 단순−참 med {e['median']:+.2f} "
              f"[{e['p05']:+.2f},{e['p95']:+.2f}] max|{e['max_abs']:.2f}| | 쪽 불일치(|b|≥5) "
              f"{v['side_disagree_outside_frontal']['count']}/{v['side_disagree_outside_frontal']['of']} "
              f"· 허리항 없이 {v['side_disagree_outside_frontal_no_torso_term']['count']} "
              f"| 정면띠 불일치 {v['side_disagree_inside_frontal']['count']}/{v['side_disagree_inside_frontal']['of']}"
              f" | 시차 r=1m med {v['parallax_only_minus_true_deg_by_range_m']['1']['median']:+.2f}")
    print("worst", out["verdict"])


if __name__ == "__main__":
    main()
