"""D438 - GF 폐루프 준비 (CPU만): ① pose1 + 킥 OFF 머리 카메라 광축 피치(FK) ② L4 오프라인 평가.

    CUDA_VISIBLE_DEVICES= env -u PYTHONPATH ~/miniforge3/envs/isaac_env/bin/python scripts/d438_gf_prep.py

입력(읽기만): reports/f4_sds_P_val20261119.json(D430 P 스냅숏 512환경 0 s·34.5 s) ·
reports/video_d435/trace_*.json(env 366 프레임별 관절각) · g1.usd(FK) ·
reports/f3_closed_loop_records*.json(기록된 GF 경보, 이전 제어기·보정).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d434_g1_visual_check as vc   # noqa: E402
import f4_gf_control as gc          # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports/d438"
CAM_OFFSET = np.array([0.08, 0.0, 0.05])   # [확실] f3_capture.py: head_link 기준 장착 위치 (D96)
FY, CY, H = 120.0, 60.0, 120               # [확실] D96 내부 파라미터 (160×120)


def head_frame(links, joints, root_pos, root_xyzw, q):
    x, y, z, w = root_xyzw
    pose = vc.fk(links, joints, vc.T(vc.quat_wxyz_to_R(w, x, y, z), np.array(root_pos)), q)
    R = pose["head_link"][:3, :3]
    fwd = R[:, 0]
    elev = math.degrees(math.asin(max(-1.0, min(1.0, float(fwd[2])))))
    pelvis_R = pose["pelvis"][:3, :3]
    yaw_rel = math.degrees(math.atan2(float((pelvis_R.T @ fwd)[1]), float((pelvis_R.T @ fwd)[0])))
    cam = pose["head_link"][:3, 3] + R @ CAM_OFFSET
    return elev, yaw_rel, float(cam[2])


def horizon_row(elev_axis_deg: float, correction_deg: float) -> float:
    """보정 뒤 광축 고도 e' = e + c → 지평선 행 = cy + fy·tan(e') (위가 0행)."""
    return CY + FY * math.tan(math.radians(elev_axis_deg + correction_deg))


def camera_part(links, joints) -> dict:
    out = {"mount": {"link": "head_link", "offset_m": CAM_OFFSET.tolist(),
                     "orientation": "head_link 자세 ⊗ pitch_correction_quat(c) — 매 정책 스텝 수동 포즈 (D96)",
                     "intrinsics": {"w": 160, "h": 120, "fx": 120, "fy": 120, "cx": 80, "cy": 60}},
           "snapshots_512": {}, "env366_series": {}}
    P = json.loads((ROOT / "reports/f4_sds_P_val20261119.json").read_text(encoding="utf-8"))
    for side in ("left", "right"):
        for tag in ("post_reset", "end"):
            s = P["sds"][side]["snapshot"][tag]
            el, yw, hz = [], [], []
            for e in range(len(s["joint_pos"])):
                a, b, c = head_frame(links, joints, s["root"][e]["pos"], s["root"][e]["quat"],
                                     dict(zip(s["joint_names"], s["joint_pos"][e])))
                el.append(a), yw.append(b), hz.append(c)
            el = np.array(el)
            out["snapshots_512"][f"{side}_{tag}"] = {
                "t_s": s["t_s"], "axis_elev_deg": _d(el), "head_yaw_vs_pelvis_deg": _d(np.array(yw)),
                "camera_height_m": _d(np.array(hz))}
    for side in ("left", "right"):
        t = json.loads((ROOT / f"reports/video_d435/trace_{side}.json").read_text(encoding="utf-8"))
        ts, el, yw = [], [], []
        for f in t["frames"]:
            a, b, _ = head_frame(links, joints, f["root_pos_w"], f["root_quat_xyzw"],
                                 dict(zip(t["joint_names"], f["joint_pos"])))
            ts.append(f["t_s"]), el.append(a), yw.append(b)
        ts, el, yw = np.array(ts), np.array(el), np.array(yw)
        out["env366_series"][side] = {
            w: {"axis_elev_deg": _d(el[(ts > a) & (ts <= b)]),
                "head_yaw_vs_pelvis_deg": _d(yw[(ts > a) & (ts <= b)])}
            for w, (a, b) in {"PRE": (0, 3), "DRIVE": (3, 4.5), "REC": (4.5, 7.5),
                              "POST": (7.5, 34.6)}.items()}
    pre = out["snapshots_512"]["left_post_reset"]["axis_elev_deg"]["median"]
    candidate = -pre
    out["prediction"] = {
        "standing_axis_elev_deg_pose1": pre,
        "candidate_correction_deg": round(candidate, 2),
        "rule": "D87·D281: 선 자세의 광축을 수평으로 — c = −(보정 전 광축 고도)",
        "horizon_row_if_reuse": {
            "v1_+8.2": round(horizon_row(pre, 8.2), 1), "v5_-3.4": round(horizon_row(pre, -3.4), 1),
            "candidate": round(horizon_row(pre, candidate), 1), "center": CY,
            "note": "120행 영상, 0행이 위. 1° ≈ 2.1행"},
        "dodge_head_elev_max_deg": max(out["env366_series"][s]["DRIVE"]["axis_elev_deg"]["max"]
                                       for s in ("left", "right")),
        "status": "[추정] FK 예측값 - E1(GPU, 승인 필요)의 영상 측정으로 확정한다. 기존 +8.2/−3.4°는 쓰지 않는다",
    }
    return out


def _d(v):
    v = np.asarray(v, float)
    return {"n": int(v.size), "median": float(np.median(v)), "p05": float(np.percentile(v, 5)),
            "p95": float(np.percentile(v, 95)), "min": float(v.min()), "max": float(v.max()),
            "std": float(v.std())}


def offline_part() -> dict:
    out = {"caveat": ("[확실] 기록은 이전 제어기(v1·v5)·이전 카메라 보정·사람 규칙 정책의 폐루프다. "
                      "L4 논리·지표 점검과 '경보 선행 시간 대 R0clip 회피 시간' 설계 비교에만 쓴다"),
           "sets": {}}
    for name in ("f3_closed_loop_records.json", "f3_closed_loop_records_v1c.json"):
        rows = json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))["rows"]
        out["sets"][name] = gc.offline_eval(rows)
    out["braking"] = gc.braking_note()
    out["clear_0p22_s_used"] = gc.CLEAR_0P22_S
    out["latencies_s"] = list(gc.ALARM_LATENCY_GRID_S)
    tl = {}
    for p in sorted((ROOT / "results/f3_closed_loop").glob("*_timeline.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        r = gc.replay(d["steps"])
        tl[p.stem] = {"events": r["events"], "counters": r["counters"],
                      "recorded_hit": d["episode"]["hit"], "bearing_deg": d["episode"]["bearing_deg"]}
    out["timeline_replay"] = tl
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    links, joints, _, _ = vc.load_usd()
    cam = camera_part(links, joints)
    (OUT / "camera_pitch_fk.json").write_text(json.dumps(cam, ensure_ascii=False, indent=1))
    off = offline_part()
    (OUT / "gf_offline_eval.json").write_text(json.dumps(off, ensure_ascii=False, indent=1))
    print(json.dumps(cam["prediction"], ensure_ascii=False, indent=1))
    for setname, s in off["sets"].items():
        for det in ("circuit_gf", "engineered", "circuit_pattern"):
            r = s[det]
            tf = r["time_feasible"]
            print(setname[:28], det, "alarm", round(r["alarm_rate"], 3), "FA", round(r["false_alarm_rate"], 3),
                  "dir", round(r["direction_correct_rate"], 3), "flip", round(r["side_flip_episode_rate"], 3),
                  "rem", {k: round(v, 3) for k, v in r["remaining_s_quantiles"].items() if k != "n"},
                  "feasible L/R@0", round(tf["lat0.00_left"]["share"], 3), round(tf["lat0.00_right"]["share"], 3),
                  "@0.22", round(tf["lat0.22_left"]["share"], 3), "@0.44", round(tf["lat0.44_left"]["share"], 3))


if __name__ == "__main__":
    main()
