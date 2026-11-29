"""D445 E - 영상 재실행 기록에서 (1) 원 D443 결과와 비교 (2) 저장한 RTX 크롭을 같은 작업자 코드에 다시 넣어 GF 좌·우 창 발화를 얻고,
기록된 해독기 점수와 **같은지** 확인한다 (같아야 영상에 쓴다). CPU.

    env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/d445_video_signals.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import f4_v3_plan as vp     # noqa: E402

DIR = ROOT / "data/derived/d445_video_rtx"
ARMS = {"G0": ("reports/f3_alarm_decoders.json", "reports/f3_alarm_timing_v5c_pooled_fa010.json"),
        "G1sym": ("reports/d443/alarm_decoders_g1sym.json", "reports/d443/alarm_timing_g1sym.json")}


def replay(crops, arm):
    from scripts.f3_detector_worker import _FakeEnv, build_signal

    T, n = crops.shape[:2]
    dec_file, timing = ARMS[arm]
    setup = {"detector": "circuit_gf", "n_envs": n, "rows": 55, "cols": 160, "fps": 50.0, "seed": 20261128,
             "timing": str(ROOT / timing), "alarm_decoders": str(ROOT / dec_file),
             "decoders": str(ROOT / "reports/f3_decoders.json"), "pilot_config": str(ROOT / "configs/F3_connectome.yaml")}
    sig, holder, _ = build_signal(setup)
    sig.reset_envs(list(range(n)), episode=0)
    orig = sig.detector_values
    cap = []

    def spy():
        v = orig()
        cap.append(np.array(v[0], float).copy())
        return v
    sig.detector_values = spy
    env = _FakeEnv(n)
    score = np.zeros((T, n))
    lat = np.zeros((T, n), bool)
    for t in range(T):
        holder["frames"] = np.ascontiguousarray(crops[t])
        a, _ = sig(env, 0)
        score[t] = sig.last_diagnostics["score"]
        lat[t] = np.asarray([float(x) for x in a]) > 0.5
    return np.stack(cap), score, lat, list(sig._cell_sides)


def main():
    info = json.loads((ROOT / "reports/d445/video_rerun_rtx.json").read_text())
    orig_sum = json.loads((ROOT / "reports/d443/pilot_summary_main.json").read_text())
    orig = {(r["block"], r["env"]): r for r in orig_sum["rows"] if r.get("has_ball")}
    save = info["save_envs"]
    out = {"save_envs": save, "cases": {}}
    for blk in info["blocks"]:
        name = blk["name"]
        ep = blk["episodes"][0]
        rec = np.load(ROOT / ep["file"])
        cam = np.load(DIR / f"{name}_ep0_camera.npz")
        for j, e in enumerate(save):
            p = ep["plan"][e]
            one = {k: rec[k][:, e] for k in rec.files}
            ev = vp.episode_events(one, p["launch_step"], info["flight_s"])
            o = orig.get((name, e))
            row = {"block": name, "env": e, "bearing": p["bearing_deg"], "aim": p["aim_dy_m"],
                   "rerun": {"hit": ev["hit"], "t_alarm_s": ev["t_alarm_s"], "lead_s": ev["lead_s"],
                             "t_first_contact_s": ev["t_first_contact_s"], "cmd_sign": ev["cmd_sign"],
                             "stop_after_release_s": ev.get("stop_after_release_s")},
                   "original_d443": None if o is None else {"hit": o["hit"], "t_alarm_s": o.get("t_alarm_s"),
                                                            "lead_s": o.get("lead_s"), "t_first_contact_s": o.get("t_first_contact_s")}}
            row["same_outcome"] = None if o is None else (o["hit"] == ev["hit"])
            out["cases"][f"{name}_env{e}"] = row
        if name.startswith("gf_"):
            arm = name.split("_")[1]
            counts, score, lat, sides = replay(cam["crop"], arm)
            rec_score = rec["score"][:, save]
            diff = float(np.abs(score - rec_score).max())
            np.savez_compressed(DIR / f"{name}_gf_lr.npz", counts=counts, score=score, latched=lat, sides=np.array(sides))
            out[f"{name}_replay"] = {"max_abs_score_diff_vs_recorded": diff, "sides": sides,
                                     "latched_equal": bool((lat == (rec["alarm"][:, save] > 0.5)).all())}
            print(name, "점수 재현 최대 차", diff, "래치 같음", out[f"{name}_replay"]["latched_equal"], flush=True)
    (ROOT / "reports/d445/video_signals.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    for k, v in out["cases"].items():
        print(k, "재실행", v["rerun"], "| 원", v["original_d443"], "| 같은 결과", v["same_outcome"])


if __name__ == "__main__":
    main()
