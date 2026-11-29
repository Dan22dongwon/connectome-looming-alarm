"""D446 A - TTC ⑦ 폐루프 헛경보 100 %의 원인을 입력 → 중간값 → 경보로 재현한다 (CPU만).

재현 경로 `[확실: 코드]`: 프레임 → 인코더(그 프레임 특징) → `ttc_window.rate_series`(기저 2 Hz + 1/TTC 포화) → 188개 입력 Poisson →
적분기 LIF(`ttc_integrator`, GF 입력 간선 예산) → 80 ms 창 발화 수 c → 해독기 p = σ(0.7751·(c − 0.53)/1.3269 − 1.3132) →
p ≥ 임계가 연속 2프레임(예열 1)이면 경보. 같은 경로를 `f3_detector_worker.build_signal`로 돈다(D445 폐루프 작업자와 같은 객체).

    env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/d446_ttc_audit.py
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
OUT = ROOT / "reports/d446"
OLD = "reports/f3_alarm_timing_v5c_pooled_fa010.json"          # D445가 쓴 파일 (D321 이전 보정)
NEW = "reports/f3_alarm_timing_v5c_pooled_fa010_d321.json"     # D321이 고친 보정


def run(clips, timing, detector="ttc_integrator", seed=20271101, alarm_decoders="reports/f3_alarm_decoders.json"):
    from scripts.f3_detector_worker import _FakeEnv, build_signal
    from src.encoder import features as fe

    T, n = clips.shape[:2]
    setup = {"detector": detector, "n_envs": n, "rows": fe.CLOSED_LOOP_ROWS, "cols": 160, "fps": 50.0, "seed": seed,
             "timing": str(ROOT / timing), "alarm_decoders": str(ROOT / alarm_decoders),
             "decoders": str(ROOT / "reports/f3_decoders.json"), "pilot_config": str(ROOT / "configs/F3_connectome.yaml")}
    sig, holder, rep = build_signal(setup)
    sig.reset_envs(list(range(n)), episode=0)
    orig = sig.detector_values
    cap = {"vals": [], "rate": [], "detected": []}

    def spy():
        v = orig()
        # 환경마다 창 발화 수 합 (TTC는 한 열, GF는 좌·우 두 열의 합)
        cap["vals"].append(np.asarray(v[0], float).reshape(len(v[2]), -1).sum(axis=1))
        cap["detected"].append([bool(f.detected) for f in v[2]])
        return v
    sig.detector_values = spy
    env = _FakeEnv(n)
    lat = np.zeros((T, n), bool)
    score = np.zeros((T, n))
    for t in range(T):
        holder["frames"] = np.ascontiguousarray(clips[t])
        a, _ = sig(env, 0)
        lat[t] = np.asarray([float(x) for x in a]) > 0.5
        score[t] = sig.last_diagnostics["score"]
    return {"lat": lat, "score": score, "count": np.array(cap["vals"]), "detected": np.array(cap["detected"]),
            "threshold": sig.threshold}


def first(lat):
    return [int(np.argmax(lat[:, j])) if lat[:, j].any() else None for j in range(lat.shape[1])]


def summ(res, fps=50.0):
    f = first(res["lat"])
    hit = [x for x in f if x is not None]
    return {"threshold": res["threshold"], "alarmed": len(hit), "of": len(f),
            "first_alarm_s": {"min": (min(hit) + 1) / fps if hit else None,
                              "median": float(np.median(hit) + 1) / fps if hit else None, "max": (max(hit) + 1) / fps if hit else None},
            "frames_with_count_ge1": float((res["count"] >= 1).mean()), "frames_with_count_ge2": float((res["count"] >= 2).mean()),
            "detected_share": float(res["detected"].mean()),
            "score_when_count0": float(np.median(res["score"][1:][res["count"][1:] == 0])) if (res["count"][1:] == 0).any() else None}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from src.encoder import features as fe
    from d440_gf_replay import to_gray_u8

    out = {}
    # (1) D445 기록: TTC 무공·발사 전 경보 시각
    d445 = json.loads((ROOT / "reports/d445/pilot_summary_main.json").read_text())
    ttc = [r for r in d445["rows"] if r.get("arm") == "TTC"]
    raw = json.loads((ROOT / "reports/d445/pilot_main.json").read_text())
    null_first = []
    for b in raw["blocks"]:
        if not b["name"].startswith("gf_TTC"):
            continue
        for ep in b["episodes"]:
            rec = np.load(ROOT / ep["file"])
            for e, p in enumerate(ep["plan"]):
                if p is None:
                    a = rec["alarm"][:, e] > 0.5
                    null_first.append(None if not a.any() else round((int(np.argmax(a)) + 1) * 0.02, 2))
    pre = sorted(round(r["t_alarm_s"], 2) for r in ttc if r.get("has_ball") and r.get("pre_launch_alarm"))
    out["d445_records"] = {"null_episodes_alarmed": sum(x is not None for x in null_first), "null_episodes": len(null_first),
                           "null_first_alarm_s": {"min": min(x for x in null_first if x), "median": float(np.median([x for x in null_first if x])),
                                                  "max": max(x for x in null_first if x)},
                           "prelaunch_alarms": len(pre), "prelaunch_first_alarm_s": {"min": pre[0], "median": float(np.median(pre)), "max": pre[-1]},
                           "timing_file_used": OLD}
    # (2) 해독기 사상: 창 발화 수 → 점수, 두 임계
    m = json.loads((ROOT / "reports/f3_alarm_decoders.json").read_text())["models"]["ttc_integrator"]
    sc = {c: 1 / (1 + math.exp(-(m["weights"][0] * (c - m["mean"][0]) / m["std"][0] + m["bias"]))) for c in range(5)}
    out["decoder_map"] = {"score_by_window_count": sc, "old_threshold": 0.164823, "new_threshold": 0.388309,
                          "old_minus_score_c0": 0.164823 - sc[0], "new_minus_score_c2": 0.388309 - sc[2],
                          "reading": ("옛 임계는 c = 0의 점수 바로 위 → 창 발화 1개면 경보. 새 임계는 c = 2의 점수 바로 위 → 창 발화 3개 이상에서 경보")}
    # (3) 빈 입력(완전히 고른 회색, 300프레임 = 6 s, 64 '에피소드') - 영상 변화가 전혀 없는 경우
    blank = np.full((300, 64, 55, 160), 200, np.uint8)
    for tag, f in (("old", OLD), ("new", NEW)):
        out[f"blank_{tag}"] = summ(run(blank, f))
    # (4) 같은 입력 두 번 (같은 시드) - 재현성
    r1, r2 = run(blank[:150, :16], OLD), run(blank[:150, :16], OLD)
    out["repeat_identical"] = {"latched_equal": bool((r1["lat"] == r2["lat"]).all()),
                               "score_max_abs_diff": float(np.abs(r1["score"] - r2["score"]).max())}
    # (5) E1 서 있기 영상 (R0clip 머리 카메라 · 보정에 안 쓴 영상) - 첫 1 s(준비) 64개 + 0.4 s 블록 640개
    e1 = json.loads((ROOT / "reports/d439/e1_raw_main.json").read_text())
    sg = np.load(ROOT / e1["frames_dir"] / "stand_gray.npz")
    fmap = {f["i"]: f for f in e1["frames"]}
    warm = [t for t, i in enumerate(sg["frame_index"]) if fmap[int(i)]["phase"] == "warm"]
    W = fe.crop_for_closed_loop(sg["gray"][warm])
    for tag, f in (("old", OLD), ("new", NEW)):
        out[f"e1_warm_1s_{tag}"] = summ(run(W, f))
    # (6) D445 영상 재실행의 발사 전 구간(서 있는 R0clip · 대기 공 수정 전 규칙 · 환경 0·17 · 블록 3) - 실제 폐루프 프레임
    vr = []
    for b in ("gate_aim0.15", "gf_G0_0.15", "gf_G1sym_0.15"):
        cam = np.load(ROOT / f"data/derived/d445_video_rtx/{b}_ep0_camera.npz")
        vr.append(cam["crop"][:70])                           # 발사(≈1.46 s) 전 1.4 s
    V = np.concatenate(vr, axis=1)
    for tag, f in (("old", OLD), ("new", NEW)):
        out[f"rerun_prelaunch_{tag}"] = summ(run(V, f))
    # (7) 오프라인 보정 결함(D321) 재현: 이름 없는 클립은 Poisson 실현이 같다
    from src.baselines import ttc_integrator as ti
    from src.encoder.features import DEFAULT_SETTINGS, CameraIntrinsics
    from src.eval.compare import load_context
    ctx = load_context("dev", pilot_config=str(ROOT / "configs/F3_connectome.yaml"))
    gf = [str(x) for x in ctx.neurons.loc[(ctx.neurons["role"] == "output") & (ctx.neurons["cell_type"] == "DNp01"), "neuron_id"]]
    edges = ctx.edges[ctx.edges["post_id"].astype(str).isin(gf)]
    settings = dict(DEFAULT_SETTINGS)
    settings.update(fe.CLOSED_LOOP_SETTINGS)
    cam = CameraIntrinsics(width=160, height=fe.CLOSED_LOOP_ROWS, fx=120.0, fy=120.0, cx=79.5, cy=59.5, fps=50.0)
    man = json.loads((ROOT / "data/derived/f3_capture_v5c_pooled/manifest_10ms.json").read_text())
    nulls = [c for c in man["clips"] if not c["has_ball"]][:12]
    res = {"unknown": [], "named": []}
    for c in nulls:
        frames = fe.crop_for_closed_loop(np.load(ROOT / c["path"]))
        for tag, cid in (("unknown", "unknown"), ("named", c["clip_id"])):
            rep = fe.encode_frames(frames, camera=cam, settings=settings, clip_id=cid)
            res[tag].append(len(ti.spike_times_ms(rep, {"half_saturation": 64.0}, seed=int(ctx.pilot["seed"]), edges=edges)))
    out["offline_seed_bug"] = {"null_clips": len(nulls), "output_spikes_clip_id_unknown": res["unknown"],
                               "output_spikes_clip_id_named": res["named"],
                               "reading": "이름 없이 부호화하면 모든 클립이 같은 Poisson 실현이다(D321) - 무공 클립 발화 0이 겹쳐 임계가 c = 0 점수로 무너진다"}
    (OUT / "ttc_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
