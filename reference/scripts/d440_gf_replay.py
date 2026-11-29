"""D440 ① - D439 E1 RTX 영상을 **폐루프와 같은 온라인 GF 경로**에 재생해 실제 회로 경보 시각을 잰다 (CPU만) [탐색].

경로 `[확실]`: `f3_detector_worker.build_signal` → `ClosedLoopSignal.__call__` (D403 폐루프가 쓰는 그 객체).
판독 = ⑥ `circuit_gf`, 보정 = 논문 2차 주 판독과 같은 `reports/f3_alarm_timing_v5c_pooled_fa010.json`
(해독기 확률 임계 0.210976 · 확정 2프레임 · 예열 1프레임) + `f3_alarm_decoders.json` · `f3_decoders.json`.
입력은 f3_capture와 같은 회색조(RGB 평균, uint8 자르기) → 상단 55행 (`crop_for_closed_loop`).

자료 한계 `[확실]`: E1은 공 판을 앞 8환경만 원영상으로 남겼다(후보마다 2판 × 8 = 16클립). 판마다 발사 전 프레임 5개
(0.1 s)뿐이다(폐루프 에피소드는 정착 1.8 s). 공은 유령 공. 보정 −2.6°의 영상은 없다(−2.7°가 0.1° · 약 0.2행 차).
무공 헛경보는 서 있기 블록(0.4 s = 20프레임, 64환경 × 블록 2개 × 후보)로만 볼 수 있다 - 에피소드 헛경보율이 아니다.

    env -u PYTHONPATH .venv/bin/python scripts/d440_gf_replay.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TIMING = "reports/f3_alarm_timing_v5c_pooled_fa010.json"
ALARM_DECODERS = "reports/f3_alarm_decoders.json"
DECODERS = "reports/f3_decoders.json"
DETECTOR = "circuit_gf"
OUT = ROOT / "reports/d440"


def to_gray_u8(rgb: np.ndarray) -> np.ndarray:
    """f3_capture와 같은 변환: float 평균 → [0,255] → uint8 (버림)."""
    return np.clip(rgb[..., :3].astype(np.float32).mean(axis=-1), 0, 255).astype(np.uint8)


def run_clips(clips: np.ndarray, seed: int = 20271101) -> dict:
    """clips: (프레임, 클립, 55, 160) uint8. 클립을 환경으로 두고 한 번에 돌린다."""
    from scripts.f3_detector_worker import _FakeEnv, build_signal
    from src.encoder import features as fe

    T, n = clips.shape[:2]
    setup = {"detector": DETECTOR, "n_envs": n, "rows": fe.CLOSED_LOOP_ROWS, "cols": 160, "fps": 50.0,
             "seed": seed, "timing": str(ROOT / TIMING), "alarm_decoders": str(ROOT / ALARM_DECODERS),
             "decoders": str(ROOT / DECODERS), "pilot_config": str(ROOT / "configs/F3_connectome.yaml")}
    signal, holder, report = build_signal(setup)
    signal.reset_envs(list(range(n)), episode=0)
    env = _FakeEnv(n)
    latched = np.zeros((T, n), bool)
    side = np.zeros((T, n))
    score = np.zeros((T, n))
    for t in range(T):
        holder["frames"] = np.ascontiguousarray(clips[t])
        alarm, direction = signal(env, 0)
        latched[t] = np.asarray([float(v) for v in alarm]) > 0.5
        side[t] = np.asarray([float(direction[e][1]) for e in range(n)])
        score[t] = np.asarray(signal.last_diagnostics["score"], float)
    return {"latched": latched, "side": side, "score": score,
            "calibration": report["calibration"], "threshold": signal.threshold,
            "min_frames": signal.min_frames, "warmup_steps": signal.warmup_steps}


def q(v):
    v = np.asarray([x for x in v if x is not None], float)
    if v.size == 0:
        return None
    return {"n": int(v.size), "median": float(np.median(v)), "p25": float(np.percentile(v, 25)),
            "p75": float(np.percentile(v, 75)), "min": float(v.min()), "max": float(v.max())}


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def main():
    from src.encoder import features as fe

    OUT.mkdir(parents=True, exist_ok=True)
    raw = json.loads((ROOT / "reports/d439/e1_raw_main.json").read_text(encoding="utf-8"))
    fdir = ROOT / raw["frames_dir"]
    sch = raw["setup"]["e1_schedule"]
    launch_off = int(round(sch["launch_at_s"] / 0.02))
    flight_steps = int(sch["flight_steps"])
    flight = float(sch["flight_s"])
    order = raw["order"]
    plans = {int(k): v for k, v in raw["plans"].items()}
    ball = np.load(fdir / "ball_rounds.npz")
    e1sum = json.loads((ROOT / "reports/d439/e1_summary_main.json").read_text(encoding="utf-8"))
    out = {"registered": "D440 (CPU 재생, 탐색)", "detector": DETECTOR, "timing": TIMING,
           "alarm_decoders": ALARM_DECODERS, "decoders": DECODERS,
           "data_limits": __doc__.split("자료 한계")[1].split("env -u")[0].strip(),
           "by_candidate": {}, "null_blocks": {}}
    started = time.monotonic()
    # 후보별 공 클립 (정방향 판 k, 역방향 판 len-1-k)
    cand = sorted(set(order), key=float)
    per_frame_geo = {}
    for f in raw["frames"]:
        if f["phase"] == "ball":
            per_frame_geo[(f["k"], f["s"])] = f
    for c in cand:
        ks = [k for k, cc in enumerate(order) if cc == c]
        frames = []
        meta = []
        for k in ks:
            arr = ball[f"k{k}"]                      # (50, 8, 120, 160, 3)
            g = fe.crop_for_closed_loop(to_gray_u8(arr))   # (50, 8, 55, 160)
            frames.append(g)
            for e in range(arr.shape[1]):
                meta.append({"k": k, "env": e, **plans[k][e]})
        clips = np.concatenate(frames, axis=1)       # (50, 16, 55, 160)
        res = run_clips(clips)
        rows = []
        for j, m in enumerate(meta):
            lat = res["latched"][:, j]
            first = int(np.argmax(lat)) if lat.any() else None
            # 공이 GF 영역(상단 55행)에 처음 들어온 프레임 - E1 영상 판독(모든 화소)
            k, e = m["k"], m["env"]
            ent = None
            for s in range(launch_off, launch_off + flight_steps):
                st = per_frame_geo[(k, s)]["ball_img"][e]
                if st["in_gf_pixels"] > 0:
                    ent = s
                    break
            rem = (lambda s: flight - (s - launch_off + 1) * 0.02)
            row = {**m, "alarm_frame": first,
                   "pre_launch_alarm": first is not None and first < launch_off,
                   "alarm_remaining_s": (None if first is None or first < launch_off else rem(first)),
                   "gf_entry_remaining_s": None if ent is None else rem(ent),
                   "alarm_after_entry_s": (None if first is None or ent is None or first < launch_off
                                           else (first - ent) * 0.02),
                   "side_at_alarm": None if first is None else float(res["side"][first, j]),
                   "max_score": float(res["score"][launch_off:, j].max())}
            b = m["bearing_deg"]
            row["direction_correct"] = (None if first is None or b == 0.0
                                        else bool((row["side_at_alarm"] > 0) == (b > 0)))
            # 충돌 예정 뒤 경보(남은 ≤ 0)는 '경보 없음'과 같이 실패로 센다
            row["alarm_in_time"] = row["alarm_remaining_s"] is not None and row["alarm_remaining_s"] > 0
            rows.append(row)
        n = len(rows)
        k_alarm = sum(r["alarm_in_time"] for r in rows)
        dc = [r["direction_correct"] for r in rows if r["direction_correct"] is not None]
        need = {"left": 0.365, "right": 0.37125}
        geo = e1sum["ball"][f"{c:+.1f}"]
        out["by_candidate"][f"{c:+.1f}"] = {
            "clips": n,
            "alarm_in_time": k_alarm, "alarm_rate": k_alarm / n, "alarm_rate_ci95": wilson(k_alarm, n),
            "pre_launch_alarms": sum(r["pre_launch_alarm"] for r in rows),
            "alarm_remaining_s": q([r["alarm_remaining_s"] for r in rows if r["alarm_in_time"]]),
            "alarm_after_gf_entry_s": q([r["alarm_after_entry_s"] for r in rows if r["alarm_in_time"]]),
            "gf_entry_remaining_s": q([r["gf_entry_remaining_s"] for r in rows]),
            "lead_ge_clear_left": sum(1 for r in rows if r["alarm_in_time"] and r["alarm_remaining_s"] >= need["left"]),
            "lead_ge_clear_right": sum(1 for r in rows if r["alarm_in_time"] and r["alarm_remaining_s"] >= need["right"]),
            "direction_correct": sum(dc), "direction_judged": len(dc),
            "e1_geometry_all64": {"t0_row_img_median": geo["t0_row_img"]["median"],
                                  "t0_in_gf_share": geo["t0_in_gf_share"],
                                  "gf_frames_centroid_share": geo["gf_frames_centroid_share"]},
            "rows": rows}
        print(f"c={c:+.1f} 경보 {k_alarm}/{n} 사전경보 {out['by_candidate'][f'{c:+.1f}']['pre_launch_alarms']} "
              f"남은시간 {out['by_candidate'][f'{c:+.1f}']['alarm_remaining_s']} 방향 {sum(dc)}/{len(dc)} "
              f"진입→경보 {out['by_candidate'][f'{c:+.1f}']['alarm_after_gf_entry_s']}", flush=True)
        out["calibration"] = res["calibration"]
        out["rule"] = {"threshold": res["threshold"], "min_frames": res["min_frames"],
                       "warmup_steps": res["warmup_steps"]}
    # 무공: 서 있기 블록 (블록마다 각도 고정, 20프레임)
    sg = np.load(fdir / "stand_gray.npz")
    gray, fidx = sg["gray"], sg["frame_index"]
    fmap = {f["i"]: f for f in raw["frames"]}
    blocks = {}
    for t, i in enumerate(fidx):
        f = fmap[int(i)]
        if f["phase"] == "stand":
            blocks.setdefault((f["k"], f["c"]), []).append(t)
    for c in cand:
        ts = [blocks[(k, cc)] for (k, cc) in blocks if cc == c]
        clips = np.concatenate([fe.crop_for_closed_loop(gray[t]) for t in ts], axis=1)
        res = run_clips(clips)
        nclip = clips.shape[1]
        fa = int(res["latched"].any(axis=0).sum())
        out["null_blocks"][f"{c:+.1f}"] = {"clips": nclip, "frames_per_clip": int(clips.shape[0]),
                                           "alarmed": fa, "rate": fa / nclip, "ci95": wilson(fa, nclip),
                                           "max_score_median": float(np.median(res["score"].max(axis=0)))}
        print(f"c={c:+.1f} 무공 블록 경보 {fa}/{nclip}", flush=True)
    out["runtime_s"] = time.monotonic() - started
    (OUT / "gf_replay_e1.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print("끝", round(out["runtime_s"]), "s")


if __name__ == "__main__":
    main()
