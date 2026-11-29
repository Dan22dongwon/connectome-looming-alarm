"""D446 B - 세 감지기(GF-G0 · GF-G1sym · TTC ⑦-d321)에 같은 무공 시험을 같은 온라인 경로로 건다 (CPU, 보정에 안 쓴 자료만).

시험: (1) 고른 회색 입력 6 s × 256 (영상 변화 0 - 입력 잡음만) (2) E1 서 있기 첫 1 s × 64 (R0clip 머리 카메라)
      (3) D445 영상 재실행 발사 전 1.4 s × 6 (서 있음) (4) 같은 재실행의 공 지난 뒤 2.3~4.4 s × 4 (로봇이 회피·정지 중 - 움직이는 상태)
TTC는 기존 ⑦을 그대로 두고 **보정만 D321 고친 파일**을 쓰는 판(⑦-d321)이다. 임계는 D445 결과로 고르지 않았다.

    env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/d446_fairness_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from d446_ttc_audit import NEW, OLD, run, summ   # noqa: E402

ARMS = {"G0": ("circuit_gf", "reports/f3_alarm_timing_v5c_pooled_fa010.json", "reports/f3_alarm_decoders.json"),
        "G1sym": ("circuit_gf", "reports/d443/alarm_timing_g1sym.json", "reports/d443/alarm_decoders_g1sym.json"),
        "TTC_d321": ("ttc_integrator", NEW, "reports/f3_alarm_decoders.json"),
        "TTC_old_D445": ("ttc_integrator", OLD, "reports/f3_alarm_decoders.json")}


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def main():
    from src.encoder import features as fe

    e1 = json.loads((ROOT / "reports/d439/e1_raw_main.json").read_text())
    sg = np.load(ROOT / e1["frames_dir"] / "stand_gray.npz")
    fmap = {f["i"]: f for f in e1["frames"]}
    warm = [t for t, i in enumerate(sg["frame_index"]) if fmap[int(i)]["phase"] == "warm"]
    sets = {"blank_6s_x256": np.full((300, 256, 55, 160), 200, np.uint8),
            "e1_stand_1s_x64": fe.crop_for_closed_loop(sg["gray"][warm])}
    pre, mov = [], []
    for b in ("gate_aim0.15", "gf_G0_0.15", "gf_G1sym_0.15"):
        cam = np.load(ROOT / f"data/derived/d445_video_rtx/{b}_ep0_camera.npz")
        pre.append(cam["crop"][:70])
        if b != "gate_aim0.15":
            mov.append(cam["crop"][115:220])          # 2.3~4.4 s: 공이 지난 뒤, 회피·관성·정지 중
    sets["rerun_prelaunch_1.4s_x6"] = np.concatenate(pre, axis=1)
    sets["rerun_moving_2.1s_x4"] = np.concatenate(mov, axis=1)
    out = {}
    for arm, (det, timing, decs) in ARMS.items():
        out[arm] = {}
        for name, X in sets.items():
            s = summ(run(X, timing, detector=det, alarm_decoders=decs))
            s["wilson95"] = wilson(s["alarmed"], s["of"])
            out[arm][name] = s
            print(arm, name, s["alarmed"], "/", s["of"], "첫 경보", s["first_alarm_s"], flush=True)
    (ROOT / "reports/d446/fairness_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
