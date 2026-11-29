"""D443 ① - dev에서 G0를 다시 적합(재현 점검)하고 G1sym(두 GF 합, 대칭)을 적합한다 (CPU · dev만, 규칙 11).

f3_fit_alarm.py의 circuit_gf 경로를 **그대로** 따른다(같은 클립·라벨·창·적합 함수·씨). 바꾸는 것은 G1sym의 입력 형태뿐이다.

    env -u PYTHONPATH .venv/bin/python scripts/d443_fit_g1sym.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports/d443"


def main():
    from scripts.f3_detect import circuit_spike_series, min_frames_for
    from scripts.f3_fit_alarm import frame_labels, lead_times, per_frame_features
    from src.eval import decoder as dec
    from src.eval.compare import encode_all, load_context

    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    reg = json.loads((ROOT / "reports/f3_alarm_decoders.json").read_text(encoding="utf-8"))
    ctx = load_context("dev", pilot_config=str(ROOT / "configs/F3_connectome.yaml"))
    reports = encode_all(ctx)
    gf_ids = [str(x) for x in ctx.neurons.loc[
        (ctx.neurons["role"] == "output") & (ctx.neurons["cell_type"] == "DNp01"), "neuron_id"]]
    side_of = dict(zip(ctx.neurons["neuron_id"].astype(str), ctx.neurons["side"]))
    clip_ids = list(ctx.clip_ids)[:int(reg["n_clips"])]
    fps = float(ctx.camera.fps)
    X, y, groups, per_clip = [], [], [], {}
    for cid in clip_ids:
        rep = reports[cid]
        labels = frame_labels(ctx.oracle[cid], rep.n_frames, fps)
        spikes = circuit_spike_series(ctx, rep, ctx.edges, cid, gf_ids, fps)
        rows = per_frame_features(spikes, gf_ids, rep.n_frames, fps, float(reg["window_ms"]))
        X.extend(rows)
        y.extend(labels)
        groups.extend([ctx.group_of[cid]] * len(rows))
        per_clip[cid] = rows
    X = np.asarray(X, float)
    seed = int(reg["models"]["circuit_gf"]["seed"])
    g0 = dec.fit_logistic(X.tolist(), y, seed=seed)
    regm = reg["models"]["circuit_gf"]
    c1 = {"weights_refit": g0["weights"], "weights_registered": regm["weights"],
          "max_abs_diff": float(np.max(np.abs(np.array(g0["weights"]) - np.array(regm["weights"])))),
          "bias_diff": abs(g0["bias"] - regm["bias"])}
    S = X.sum(axis=1, keepdims=True)
    one = dec.fit_logistic(S.tolist(), y, seed=seed)
    mu, sd, w = float(one["mean"][0]), float(one["std"][0]), float(one["weights"][0])
    g1 = {"form": "logistic", "weights": [w, w], "bias": float(one["bias"]),
          "mean": [mu / 2, mu / 2], "std": [sd, sd], "n_features": 2,
          "symmetric": "두 GF 창 발화 합 s 하나의 1차원 로지스틱을 [w, w]·mean μ/2·std σ로 적음 → 세포를 맞바꿔도 같다",
          "fit_1d": {k: one[k] for k in ("weights", "bias", "mean", "std")},
          "seed": seed, "detector": "circuit_gf", "n_frames": len(y)}
    # 같은 확률인지 (2열 표현 = 1차원 적합)
    p2 = dec.predict_proba(g1, X.tolist())
    p1 = dec.predict_proba(one, S.tolist())
    g1["representation_max_abs_diff"] = float(np.max(np.abs(np.asarray(p2) - np.asarray(p1))))
    g1["fit_accuracy"] = dec.accuracy(g1, X.tolist(), y)
    cv = dec.group_cv_report(S.tolist(), y, groups, k=5, seed=seed)
    g1["cross_validation"] = {"accuracy": cv["accuracy"], "n_folds": cv.get("n_folds")}
    probs = {cid: [float(p) for p in dec.predict_proba(g1, rows)] for cid, rows in per_clip.items()}
    g1["dev_alarm_timing"] = lead_times(probs, {cid: ctx.oracle[cid] for cid in per_clip}, fps,
                                        ceiling=0.20, min_frames=min_frames_for("circuit_gf"))
    dev_stats = {"gf_columns": [{"id": i, "side": side_of.get(i)} for i in gf_ids],
                 "corr_between_gf_columns": float(np.corrcoef(X[:, 0], X[:, 1])[0, 1]),
                 "mean_counts": X.mean(axis=0).tolist(), "positive_share": float(np.mean(y)),
                 "g0_fit_accuracy": dec.accuracy(g0, X.tolist(), y)}
    base = {k: reg[k] for k in ("stage", "split", "form", "label_rule", "window_ms", "n_clips",
                                "n_approach_clips", "graph_version", "graph_hash") if k in reg}
    for name, model in (("g0_refit", g0), ("g1sym", g1)):
        (OUT / f"alarm_decoders_{name}.json").write_text(json.dumps(
            {**base, "models": {"circuit_gf": model}, "registered": "D443",
             "note": f"[확실] {name} - dev만. D403 등록 파일은 바꾸지 않았다"}, ensure_ascii=False, indent=1))
    out = {"C1_refit": c1, "dev_stats": dev_stats,
           "g1sym": {k: g1[k] for k in ("weights", "bias", "mean", "std", "fit_accuracy", "cross_validation",
                                        "representation_max_abs_diff", "dev_alarm_timing")},
           "g0_registered": {k: regm[k] for k in ("weights", "bias", "fit_accuracy", "cross_validation", "dev_alarm_timing")},
           "runtime_s": time.monotonic() - t0}
    (OUT / "fit_g1sym.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
