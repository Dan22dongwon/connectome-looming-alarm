"""D443 ② - E1 영상(평가 전용, 씨 20261125)에서 G0 대 G1sym을 같은 온라인 경로로 비교한다 (CPU).

같은 공 80클립(원본 · 좌우 반전) · 서 있기 무공 블록 640(0.4 s). GF 회로·인코더·확정 규칙은 같고 해독기·임계만 다르다.

    env -u PYTHONPATH .venv/bin/python scripts/d443_cpu_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from d440_gf_replay import to_gray_u8   # noqa: E402

ARMS = {"G0": {"alarm_decoders": "reports/f3_alarm_decoders.json",
               "timing": "reports/f3_alarm_timing_v5c_pooled_fa010.json"},
        "G1sym": {"alarm_decoders": "reports/d443/alarm_decoders_g1sym.json",
                  "timing": "reports/d443/alarm_timing_g1sym.json"}}


def run(clips, arm, seed=20271101):
    from scripts.f3_detector_worker import _FakeEnv, build_signal
    from src.encoder import features as fe

    T, n = clips.shape[:2]
    setup = {"detector": "circuit_gf", "n_envs": n, "rows": fe.CLOSED_LOOP_ROWS, "cols": 160, "fps": 50.0,
             "seed": seed, "timing": str(ROOT / ARMS[arm]["timing"]),
             "alarm_decoders": str(ROOT / ARMS[arm]["alarm_decoders"]),
             "decoders": str(ROOT / "reports/f3_decoders.json"),
             "pilot_config": str(ROOT / "configs/F3_connectome.yaml")}
    sig, holder, rep = build_signal(setup)
    sig.reset_envs(list(range(n)), episode=0)
    env = _FakeEnv(n)
    lat = np.zeros((T, n), bool)
    score = np.zeros((T, n))
    side = np.zeros((T, n))
    for t in range(T):
        holder["frames"] = np.ascontiguousarray(clips[t])
        a, d = sig(env, 0)
        lat[t] = np.asarray([float(x) for x in a]) > 0.5
        side[t] = [float(d[e][1]) for e in range(n)]
        score[t] = sig.last_diagnostics["score"]
    return {"lat": lat, "score": score, "side": side, "threshold": sig.threshold,
            "calibration": rep["calibration"], "min_frames": sig.min_frames}


def main():
    from src.encoder import features as fe

    raw = json.loads((ROOT / "reports/d439/e1_raw_main.json").read_text(encoding="utf-8"))
    sch = raw["setup"]["e1_schedule"]
    off = int(round(sch["launch_at_s"] / 0.02))
    flight = float(sch["flight_s"])
    plans = {int(k): v for k, v in raw["plans"].items()}
    ball = np.load(ROOT / raw["frames_dir"] / "ball_rounds.npz")
    clips, meta = [], []
    for k in range(len(raw["order"])):
        g = fe.crop_for_closed_loop(to_gray_u8(ball[f"k{k}"]))
        clips.append(g)
        meta += [{"k": k, "c": raw["order"][k], "env": e, **plans[k][e]} for e in range(g.shape[1])]
    X = np.concatenate(clips, axis=1)
    sg = np.load(ROOT / raw["frames_dir"] / "stand_gray.npz")
    fmap = {f["i"]: f for f in raw["frames"]}
    blocks = {}
    for t, i in enumerate(sg["frame_index"]):
        f = fmap[int(i)]
        if f["phase"] == "stand":
            blocks.setdefault(f["k"], []).append(t)
    N = np.concatenate([fe.crop_for_closed_loop(sg["gray"][ts]) for _, ts in sorted(blocks.items())], axis=1)
    bear = np.array([m["bearing_deg"] for m in meta])
    out = {"eval_inputs": {"e1_frames": raw["frames_dir"], "e1_seed": raw["setup"].get("seed"),
                           "ball_clips": int(X.shape[1]), "null_blocks": int(N.shape[1])}, "arms": {}}
    for arm in ARMS:
        A = {}
        for tag, data in (("orig", X), ("mirror", np.ascontiguousarray(X[..., ::-1]))):
            r = run(data, arm)
            fr = [int(np.argmax(r["lat"][:, j])) if r["lat"][:, j].any() else None for j in range(data.shape[1])]
            lead = [None if f is None or f < off else flight - (f - off + 1) * 0.02 for f in fr]
            A[tag] = {"lead": lead, "pre": [f is not None and f < off for f in fr],
                      "side": [None if f is None else float(r["side"][f, j]) for j, f in enumerate(fr)],
                      "score_by_frame": {s: [round(float(x), 4) for x in r["score"][off:off + 25, sel].mean(1)]
                                         for s, sel in (("left", bear > 0), ("right", bear < 0), ("frontal", bear == 0))},
                      "threshold": r["threshold"], "calibration": r["calibration"]}
        rn = run(N, arm)
        A["null_alarms"] = int(rn["lat"].any(axis=0).sum())
        A["null_blocks"] = int(N.shape[1])
        A["null_max_score_median"] = float(np.median(rn["score"].max(axis=0)))

        def med(v):
            v = [x for x in v if x is not None]
            return float(np.median(v)) if v else None
        summ = {}
        for tag in ("orig", "mirror"):
            L = A[tag]["lead"]
            summ[tag] = {
                "in_time": sum(1 for x in L if x is not None and x > 0), "pre_launch": sum(A[tag]["pre"]),
                "left": med([L[j] for j in np.flatnonzero(bear > 0)]),
                "right": med([L[j] for j in np.flatnonzero(bear < 0)]),
                "frontal": med([L[j] for j in np.flatnonzero(bear == 0)]),
                "dir_correct": sum(1 for j in range(len(L)) if bear[j] != 0 and A[tag]["side"][j] is not None
                                   and (A[tag]["side"][j] > 0) == ((bear[j] > 0) if tag == "orig" else (bear[j] < 0))),
                "dir_judged": sum(1 for j in range(len(L)) if bear[j] != 0 and A[tag]["side"][j] is not None)}
            summ[tag]["lr_gap"] = (None if summ[tag]["left"] is None or summ[tag]["right"] is None
                                   else summ[tag]["left"] - summ[tag]["right"])
        A["summary"] = summ
        out["arms"][arm] = A
        print(arm, "임계", A["orig"]["threshold"], json.dumps(summ, ensure_ascii=False), "무공", A["null_alarms"], "/", A["null_blocks"])
    # 같은 공 짝: 선행 차 G1sym − G0
    d = [(a - b) if a is not None and b is not None else None
         for a, b in zip(out["arms"]["G1sym"]["orig"]["lead"], out["arms"]["G0"]["orig"]["lead"])]
    out["paired_lead_diff_g1_minus_g0"] = {
        s: (lambda v: {"median": float(np.median(v)), "n": len(v)} if v else None)(
            [d[j] for j in np.flatnonzero(sel) if d[j] is not None])
        for s, sel in (("left", bear > 0), ("right", bear < 0), ("frontal", bear == 0))}
    g0, g1 = out["arms"]["G0"], out["arms"]["G1sym"]
    out["gates"] = {
        "C3_in_time": [g1["summary"]["orig"]["in_time"], g0["summary"]["orig"]["in_time"],
                       g1["summary"]["orig"]["in_time"] >= g0["summary"]["orig"]["in_time"] - 2],
        "C4_null": [g1["null_alarms"], g0["null_alarms"], g1["null_alarms"] <= g0["null_alarms"] + 3],
        "C5_lr_gap": [g1["summary"]["orig"]["lr_gap"], abs(g1["summary"]["orig"]["lr_gap"]) <= 0.04 + 1e-9]}
    print("짝 선행 차", out["paired_lead_diff_g1_minus_g0"])
    print("관문", out["gates"])
    p = ROOT / "reports/d443"
    (p / "cpu_eval_e1.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
