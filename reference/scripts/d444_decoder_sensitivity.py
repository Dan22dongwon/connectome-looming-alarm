"""D444 A - G0 대 G1sym: 대칭성과 민감도를 떼어 본다 (CPU, 보정 자료 + E1 영상만).

보정 규칙은 등록 그대로(`f3_detect.calibrate`: 무공 클립 헛경보율 ≤ 상한인 가장 낮은 임계 · 연속 2프레임).
평가 시드(D441 · D443)와 결과는 쓰지 않는다. E1은 고정 임계를 적용해 보기만 한다(임계를 고르지 않는다).

    env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/d444_decoder_sensitivity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "reports/d444"


def prob(model, X):
    z = ((np.asarray(X, float) - np.asarray(model["mean"])) / np.asarray(model["std"])) @ np.asarray(model["weights"]) + model["bias"]
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


def q(v):
    v = np.asarray([x for x in v if x is not None], float)
    return None if v.size == 0 else {"n": int(v.size), "median": float(np.median(v)), "p25": float(np.percentile(v, 25)),
                                     "p75": float(np.percentile(v, 75))}


def main():
    from scripts.f3_detect import calibrate, first_crossing
    from src.eval import decoder as dec

    reg = json.loads((ROOT / "reports/f3_alarm_decoders.json").read_text())["models"]["circuit_gf"]
    g1 = json.loads((ROOT / "reports/d443/alarm_decoders_g1sym.json").read_text())["models"]["circuit_gf"]
    w = np.array(reg["weights"])
    models = {"G0": reg, "G1sym": g1,
              "G0_swapped": dict(reg, weights=w[::-1].tolist(), mean=reg["mean"][::-1], std=reg["std"][::-1]),
              "G0_mean_weights": dict(reg, weights=[float(np.abs(w).mean() * np.sign(w.sum()))] * 2)}
    capf = np.load(OUT / "capture_gf_features.npz")
    capm = json.loads((OUT / "capture_meta.json").read_text())
    clips = capm["clips"]
    fps = float(capm["fps"])
    null = [c for c in clips if not c["has_ball"]]
    ball = [c for c in clips if c["has_ball"]]
    out = {"gf_columns": capm["gf_columns"], "calibration_data": "data/derived/f3_capture_v5c_pooled (공 768 · 무공 768)"}

    def series(m, c):
        return prob(m, capf[c["clip_id"]])

    def lead_stats(m, thr, src="capture"):
        L, R, n_alarm = [], [], 0
        for c in ball:
            s = series(m, c)
            f = first_crossing(s, thr, 2)
            arrive = c["pre_steps"] + c["flight_steps"]
            lead = None if f is None else (arrive - f) / fps
            if lead is not None and lead > 0:
                n_alarm += 1
                (L if c["bearing_deg"] > 0 else R).append(lead)
        return {"alarm_rate": n_alarm / len(ball), "lead_left": q(L), "lead_right": q(R),
                "lr_gap": (np.median(L) - np.median(R)) if L and R else None}

    # A1 점수 분포 · A3 동일 헛경보 · A4 동일 경보율 · A5 반사실
    A = {}
    for name, m in models.items():
        nulls = [series(m, c) for c in null]
        peak_null = [float(s.max()) for s in nulls]
        peak_ball = [float(series(m, c).max()) for c in ball]
        thr_reg = calibrate(nulls, ceiling=0.10, min_frames=2)
        row = {"null_peak": q(peak_null), "ball_peak": q(peak_ball), "threshold_fa_le_0.10": thr_reg, "by_fa": {}}
        for fa in (0.02, 0.043, 0.0885, 0.10):
            thr = calibrate(nulls, ceiling=fa, min_frames=2)
            realized = sum(first_crossing(s, thr, 2) is not None for s in nulls) / len(nulls)
            row["by_fa"][f"{fa}"] = {"threshold": thr, "realized_fa": realized, **lead_stats(m, thr)}
        A[name] = row
    # 동일 경보율: G0의 경보율(0.10 상한에서)과 같은 경보율을 G1sym에서 주는 가장 높은 임계
    target = A["G0"]["by_fa"]["0.1"]["alarm_rate"]
    nulls1 = [series(models["G1sym"], c) for c in null]
    cand = sorted({float(v) for c in ball for v in series(models["G1sym"], c)})
    best = None
    for thr in cand:
        st = lead_stats(models["G1sym"], thr)
        if st["alarm_rate"] >= target - 1e-12:
            best = (thr, st)
        else:
            break
    if best:
        thr, st = best
        A["G1sym"]["equal_alarm_rate_to_G0"] = {"target_alarm_rate": target, "threshold": thr,
                                                "realized_fa": sum(first_crossing(s, thr, 2) is not None for s in nulls1) / len(nulls1),
                                                **st}
    out["capture"] = A
    # E1(평가 영상): 보정 자료에서 정한 임계를 그대로 적용 (FA 0.10 · 0.043 두 수준)
    from d442_gf_sides import run as run_e1
    from d440_gf_replay import to_gray_u8
    from src.encoder import features as fe

    raw = json.loads((ROOT / "reports/d439/e1_raw_main.json").read_text())
    off = int(round(raw["setup"]["e1_schedule"]["launch_at_s"] / 0.02))
    flight = float(raw["setup"]["e1_schedule"]["flight_s"])
    plans = {int(k): v for k, v in raw["plans"].items()}
    ballz = np.load(ROOT / raw["frames_dir"] / "ball_rounds.npz")
    X, bear = [], []
    for k in range(len(raw["order"])):
        X.append(fe.crop_for_closed_loop(to_gray_u8(ballz[f"k{k}"])))
        bear += [plans[k][e]["bearing_deg"] for e in range(X[-1].shape[1])]
    X = np.concatenate(X, axis=1)
    bear = np.array(bear)
    vals, _, sides, _, _, _ = run_e1(X)                    # (T, 80, 2) GF 창 발화 - 회로 그대로
    E = {}
    for name, m in models.items():
        P = prob(m, vals.reshape(-1, 2)).reshape(vals.shape[:2])
        E[name] = {}
        for fa in ("0.043", "0.1"):
            thr = A[name]["by_fa"][fa]["threshold"]
            leads = []
            for j in range(P.shape[1]):
                f = first_crossing(P[1:, j], thr, 2)          # 예열 1프레임 (폐루프 규칙)
                f = None if f is None else f + 1
                leads.append(None if f is None or f < off else flight - (f - off + 1) * 0.02)
            L = [leads[j] for j in np.flatnonzero(bear > 0) if leads[j] is not None]
            R = [leads[j] for j in np.flatnonzero(bear < 0) if leads[j] is not None]
            E[name][f"fa{fa}"] = {"threshold": thr, "alarms": sum(x is not None for x in leads), "left": q(L), "right": q(R),
                                  "lr_gap": (np.median(L) - np.median(R)) if L and R else None}
    out["e1_fixed_thresholds"] = E
    # A2 dev 지표 · A6 G0 치우침의 민감도
    devf = np.load(OUT / "dev_gf_features.npz")
    devm = json.loads((OUT / "dev_meta.json").read_text())
    Xd, yd, gd, sd = [], [], [], []
    for c in devm["clips"]:
        x = devf[c["clip_id"]]
        Xd.append(x)
        yd += c["labels"]
        gd += [c["group"]] * len(x)
    Xd = np.concatenate(Xd)
    yd = np.asarray(yd)
    from src.eval.compare import load_context
    ctx = load_context("dev", pilot_config=str(ROOT / "configs/F3_connectome.yaml"))
    side_n = {"left": 0, "right": 0, "frontal": 0, "null": 0}
    for c in devm["clips"]:
        o = ctx.oracle[c["clip_id"]]
        if o.get("collision_time_s") is None:
            side_n["null"] += 1
            continue
        az = [p["azimuth_rad"] for p in o["object_pose"] if abs(p["azimuth_rad"]) > 1e-6]
        a = float(np.mean(az)) if az else 0.0
        side_n["left" if a > 0.01 else "right" if a < -0.01 else "frontal"] += 1

    def lat(m):
        ww = np.abs(np.asarray(m["weights"]))
        return float((ww[1] - ww[0]) / (ww.sum() + 1e-12))      # +1 = 왼쪽 GF만 (열 [오른쪽, 왼쪽])
    sens = {"registered": {"weights": reg["weights"], "laterality": lat(reg)}}
    for s in (20271101, 1, 2, 3):
        m = dec.fit_logistic(Xd, yd, seed=s)
        sens[f"seed{s}"] = {"weights": m["weights"], "laterality": lat(m)}
    for l2 in (0.0, 1e-4, 1e-2, 1e-1):
        m = dec.fit_logistic(Xd, yd, seed=20271101, l2=l2)
        sens[f"l2_{l2}"] = {"weights": m["weights"], "laterality": lat(m)}
    m = dec.fit_logistic(Xd, yd, seed=20271101, steps=40000)
    sens["steps40000"] = {"weights": m["weights"], "laterality": lat(m)}
    Xm = np.vstack([Xd, Xd[:, ::-1]])
    m = dec.fit_logistic(Xm, np.concatenate([yd, yd]), seed=20271101)
    sens["mirror_augmented"] = {"weights": m["weights"], "laterality": lat(m)}
    rng = np.random.default_rng(20261129)
    groups = sorted(set(gd))
    gidx = {g: np.flatnonzero(np.asarray(gd) == g) for g in groups}
    boots = []
    for _ in range(30):
        pick = rng.choice(groups, len(groups))
        idx = np.concatenate([gidx[g] for g in pick])
        boots.append(lat(dec.fit_logistic(Xd[idx], yd[idx], seed=20271101)))
    sens["group_bootstrap_laterality"] = q(boots)
    sens["group_bootstrap_sign_share_left"] = float(np.mean(np.array(boots) > 0))
    out["dev"] = {"corr_gf_columns": float(np.corrcoef(Xd[:, 0], Xd[:, 1])[0, 1]),
                  "mean_counts_[R,L]": Xd.mean(0).tolist(),
                  "mean_counts_positive_frames_[R,L]": Xd[yd > 0.5].mean(0).tolist(),
                  "approach_side_counts": side_n, "fit_sensitivity": sens}
    (OUT / "decoder_sensitivity.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    for name, r in A.items():
        print(name, "임계(0.10)", round(r["threshold_fa_le_0.10"], 6), "무공 정점", {k: round(v, 3) for k, v in r["null_peak"].items() if k != "n"},
              "공 정점", {k: round(v, 3) for k, v in r["ball_peak"].items() if k != "n"})
        for fa, s in r["by_fa"].items():
            print(f"   FA≤{fa}: 임계 {s['threshold']:.4f} 실현 {s['realized_fa']:.3f} 경보율 {s['alarm_rate']:.3f} 좌 {s['lead_left']['median']:.3f} 우 {s['lead_right']['median']:.3f} 차 {s['lr_gap']:+.3f}")
    print("G1sym 동일 경보율", {k: v for k, v in A["G1sym"].get("equal_alarm_rate_to_G0", {}).items() if k in ("target_alarm_rate", "threshold", "realized_fa", "alarm_rate", "lr_gap")})
    for name, r in E.items():
        print("E1", name, {fa: (s["alarms"], s["left"] and round(s["left"]["median"], 3), s["right"] and round(s["right"]["median"], 3), s["lr_gap"] and round(s["lr_gap"], 3)) for fa, s in r.items()})
    print("dev", json.dumps({k: v for k, v in out["dev"].items() if k != "fit_sensitivity"}))
    for k, v in sens.items():
        print("  ", k, v)


if __name__ == "__main__":
    main()
