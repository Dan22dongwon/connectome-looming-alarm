"""D445 D 사전검사 - 네 감지기 팔(G0 · G1sym · TTC ⑦ · KEEPW1)을 E1 영상(평가 전용)으로 폐루프와 같은 온라인 경로에서 돌린다 (CPU).

TTC ⑦ 점검 `[확실: 코드]`: 입력 = 인코더의 그 프레임 특징(각크기·팽창률, 인과 차분)뿐 → 1/TTC = 팽창률/각크기 → 포화 입력률 →
GF 입력 간선 예산으로 만든 적분기(LIF) → 80 ms 창 발화 → 등록 해독기(가중치 0.7751) → 등록 임계 0.164823(v5c 캡처 FA ≤ 0.10 규칙,
실현 FA 0.0) · 확정 2 · 예열 1. 정답 위치·충돌 시각·미래 프레임은 들어가지 않는다(`ClosedLoopSignal.detector_values`).

    env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/d445_arm_check.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import f4_d445_plan as pp            # noqa: E402
from d440_gf_replay import to_gray_u8  # noqa: E402


def run(clips, spec, seed=20271101):
    from scripts.f3_detector_worker import _FakeEnv, build_signal
    from src.encoder import features as fe

    T, n = clips.shape[:2]
    setup = {"detector": spec["detector"], "n_envs": n, "rows": fe.CLOSED_LOOP_ROWS, "cols": 160, "fps": 50.0, "seed": seed,
             "timing": None if spec["timing"] is None else str(ROOT / spec["timing"]),
             "alarm_decoders": str(ROOT / (spec["alarm_decoders"] or "reports/f3_alarm_decoders.json")),
             "decoders": str(ROOT / "reports/f3_decoders.json"),
             "readout_report": None if spec["readout_report"] is None else str(ROOT / spec["readout_report"]),
             "pilot_config": str(ROOT / "configs/F3_connectome.yaml")}
    sig, holder, rep = build_signal(setup)
    sig.reset_envs(list(range(n)), episode=0)
    env = _FakeEnv(n)
    lat = np.zeros((T, n), bool)
    side = np.zeros((T, n))
    t0 = time.monotonic()
    for t in range(T):
        holder["frames"] = np.ascontiguousarray(clips[t])
        a, d = sig(env, 0)
        lat[t] = np.asarray([float(x) for x in a]) > 0.5
        side[t] = [float(d[e][1]) for e in range(n)]
    return lat, side, rep["calibration"], (time.monotonic() - t0) / T


def main():
    from src.encoder import features as fe

    raw = json.loads((ROOT / "reports/d439/e1_raw_main.json").read_text())
    off = int(round(raw["setup"]["e1_schedule"]["launch_at_s"] / 0.02))
    flight = float(raw["setup"]["e1_schedule"]["flight_s"])
    plans = {int(k): v for k, v in raw["plans"].items()}
    ball = np.load(ROOT / raw["frames_dir"] / "ball_rounds.npz")
    X, bear = [], []
    for k in range(len(raw["order"])):
        X.append(fe.crop_for_closed_loop(to_gray_u8(ball[f"k{k}"])))
        bear += [plans[k][e]["bearing_deg"] for e in range(X[-1].shape[1])]
    X = np.concatenate(X, axis=1)
    bear = np.array(bear)
    sg = np.load(ROOT / raw["frames_dir"] / "stand_gray.npz")
    fmap = {f["i"]: f for f in raw["frames"]}
    blocks = {}
    for t, i in enumerate(sg["frame_index"]):
        f = fmap[int(i)]
        if f["phase"] == "stand":
            blocks.setdefault(f["k"], []).append(t)
    N = np.concatenate([fe.crop_for_closed_loop(sg["gray"][ts]) for _, ts in sorted(blocks.items())], axis=1)
    out = {}
    for arm, spec in pp.ARMS.items():
        if spec["kind"] != "worker":
            continue
        lat, side, cal, sec = run(X, spec)
        fr = [int(np.argmax(lat[:, j])) if lat[:, j].any() else None for j in range(X.shape[1])]
        lead = [None if f is None or f < off else flight - (f - off + 1) * 0.02 for f in fr]
        L = [lead[j] for j in np.flatnonzero(bear > 0) if lead[j] is not None]
        R = [lead[j] for j in np.flatnonzero(bear < 0) if lead[j] is not None]
        dc = [(side[fr[j], j] > 0) == (bear[j] > 0) for j in range(len(fr)) if fr[j] is not None and bear[j] != 0]
        latn, _, _, _ = run(N, spec)
        out[arm] = {"calibration": cal, "in_time": sum(1 for x in lead if x is not None and x > 0),
                    "pre_launch": sum(1 for f in fr if f is not None and f < off), "of": len(fr),
                    "lead_median": float(np.median([x for x in lead if x is not None])) if any(x is not None for x in lead) else None,
                    "lead_left": float(np.median(L)) if L else None, "lead_right": float(np.median(R)) if R else None,
                    "direction_correct": [int(sum(dc)), len(dc)], "null_block_alarms": [int(latn.any(axis=0).sum()), int(N.shape[1])],
                    "worker_seconds_per_frame_80clips": sec}
        print(arm, json.dumps(out[arm], ensure_ascii=False, default=float), flush=True)
    p = ROOT / "reports/d445"
    p.mkdir(parents=True, exist_ok=True)
    (p / "arm_check_e1.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
