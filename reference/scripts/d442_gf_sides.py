"""D442 ③ - 좌우 비대칭의 위치: GF 두 세포의 발화(원본·반전)와 경보 해독기 가중치 (CPU, 탐색).

등록 ⑥ 판독은 바꾸지 않는다. 반사실 판독(가중치를 두 GF에 평균 · 맞바꿈)은 **원인 확인용 계산**이고
결과 판독이 아니다 `[확실]`.

    env -u PYTHONPATH .venv/bin/python scripts/d442_gf_sides.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from d440_gf_replay import ALARM_DECODERS, DECODERS, TIMING, to_gray_u8   # noqa: E402


def run(clips, seed=20271101):
    from scripts.f3_detector_worker import _FakeEnv, build_signal
    from src.encoder import features as fe

    T, n = clips.shape[:2]
    setup = {"detector": "circuit_gf", "n_envs": n, "rows": fe.CLOSED_LOOP_ROWS, "cols": 160, "fps": 50.0,
             "seed": seed, "timing": str(ROOT / TIMING), "alarm_decoders": str(ROOT / ALARM_DECODERS),
             "decoders": str(ROOT / DECODERS), "pilot_config": str(ROOT / "configs/F3_connectome.yaml")}
    sig, holder, rep = build_signal(setup)
    sig.reset_envs(list(range(n)), episode=0)
    orig = sig.detector_values
    cap = []

    def spy():
        v = orig()
        cap.append(np.array(v[0], float).copy())
        return v
    sig.detector_values = spy
    env = _FakeEnv(n)
    lat = np.zeros((T, n), bool)
    for t in range(T):
        holder["frames"] = np.ascontiguousarray(clips[t])
        a, _ = sig(env, 0)
        lat[t] = np.asarray([float(x) for x in a]) > 0.5
    return np.stack(cap), lat, list(sig._cell_sides), sig.alarm_model, sig.threshold, sig.min_frames


def alarm_frames(values, model, thr, min_frames, warm=1):
    """등록 규칙(로지스틱 확률 ≥ 임계, 연속 min_frames, 예열 1)을 같은 식으로 다시 계산."""
    w, b = np.array(model["weights"]), float(model["bias"])
    mu, sd = np.array(model["mean"]), np.array(model["std"])
    z = ((values - mu) / sd) @ w + b
    p = 1 / (1 + np.exp(-z))
    T, n = p.shape
    out = []
    for j in range(n):
        run_, first = 0, None
        for t in range(T):
            if t < warm:
                continue
            run_ = run_ + 1 if p[t, j] >= thr else 0
            if run_ >= min_frames and first is None:
                first = t
        out.append(first)
    return out


def main():
    from src.encoder import features as fe

    raw = json.loads((ROOT / "reports/d439/e1_raw_main.json").read_text(encoding="utf-8"))
    sch = raw["setup"]["e1_schedule"]
    off = int(round(sch["launch_at_s"] / 0.02))
    flight = float(sch["flight_s"])
    plans = {int(k): v for k, v in raw["plans"].items()}
    ball = np.load(ROOT / raw["frames_dir"] / "ball_rounds.npz")
    clips, bear = [], []
    for k in range(len(raw["order"])):
        g = fe.crop_for_closed_loop(to_gray_u8(ball[f"k{k}"]))
        clips.append(g)
        bear += [plans[k][e]["bearing_deg"] for e in range(g.shape[1])]
    X = np.concatenate(clips, axis=1)
    bear = np.array(bear)
    out = {}
    for tag, data in (("orig", X), ("mirror", np.ascontiguousarray(X[..., ::-1]))):
        vals, lat, sides, model, thr, mf = run(data)
        out.setdefault("sides", sides)
        out["model"] = {k: model[k] for k in ("weights", "bias", "mean", "std")}
        out["threshold"], out["min_frames"] = thr, mf
        # 재계산 경보가 작업자 래치와 같은지 (같은 식인지 검증)
        rec = alarm_frames(vals, model, thr, mf)
        got = [int(np.argmax(lat[:, j])) if lat[:, j].any() else None for j in range(lat.shape[1])]
        out[f"{tag}_recompute_matches"] = int(sum(a == b for a, b in zip(rec, got)))
        w = np.array(model["weights"])
        variants = {"registered": w, "mean_abs_both": np.full(2, np.abs(w).mean()) * np.sign(w.sum()),
                    "swapped": w[::-1]}
        res = {}
        for name, ww in variants.items():
            fr = alarm_frames(vals, dict(model, weights=ww.tolist()), thr, mf)
            lead = [None if f is None or f < off else flight - (f - off + 1) * 0.02 for f in fr]
            res[name] = {}
            for side, sel in (("from_left", bear > 0), ("from_right", bear < 0), ("frontal", bear == 0)):
                L = [lead[j] for j in np.flatnonzero(sel) if lead[j] is not None]
                pre = sum(1 for j in np.flatnonzero(sel) if fr[j] is not None and fr[j] < off)
                res[name][side] = {"median_lead_s": float(np.median(L)) if L else None, "n_alarm": len(L),
                                   "n": int(sel.sum()), "pre_launch": pre}
        out[f"{tag}_leads"] = res
        # GF 세포별 창 발화 (발사 뒤 0~0.3 s 평균)
        win = vals[off:off + 15]
        out[f"{tag}_mean_counts"] = {
            side: {s: float(win[:, sel, i].mean()) for i, s in enumerate(sides)}
            for side, sel in (("from_left", bear > 0), ("from_right", bear < 0), ("frontal", bear == 0))}
    p = ROOT / "reports/d442"
    p.mkdir(parents=True, exist_ok=True)
    (p / "gf_sides.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print("sides", out["sides"], "weights", out["model"]["weights"], "recompute", out["orig_recompute_matches"], out["mirror_recompute_matches"])
    for tag in ("orig", "mirror"):
        print(tag, "counts", json.dumps(out[f"{tag}_mean_counts"]))
        for name, r in out[f"{tag}_leads"].items():
            print("  ", tag, name, {k: (v["median_lead_s"], v["n_alarm"], v["pre_launch"]) for k, v in r.items()})


if __name__ == "__main__":
    main()
