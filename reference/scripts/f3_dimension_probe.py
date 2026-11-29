"""`[탐색]` 해독기 **입력 차원**과 **자료 전이 손실**의 관계 (D162가 추가로 등록한 측정).

왜: 로봇 캡처에서 경보 판독이 갈렸고(② ≥0.43 s 0.909 대 0.304) 그 몫이 **dev에서
적합한 가중치를 캡처로 전이**하는 데서 오는 것으로 보인다 `[추정]`. 전이 손실이 **입력
차원**과 함께 커지는지 보려면 같은 감지기를 **차원만 줄여** 같은 절차로 돌려 보면 된다.

재는 것: ② DN 패턴의 특징을 **31차원(세포별)**과 **2차원(반구 합)**으로 두고, 각각
dev에서 경보·방향 해독기를 적합해 **로봇 캡처에 적용**한다. 비교축은 네 개다 —
dev 교차검증 · 캡처 경보 시점 · 캡처 ≥0.43 s 비율 · 캡처 방향 정답률.

**측정만이고 주 결과가 아니다**(D162: 순위를 바꾸는 근거로 쓰지 않는다). ⑥ GF 단독이
이미 2차원이므로 "2차원 ②"가 ⑥처럼 올라가면 차원이 원인이라는 쪽이고, 그대로면
차원이 아니라 **가중치가 담은 것**이 원인이라는 쪽이다.

    python scripts/f3_dimension_probe.py              # dev 적합 + 캡처 적용
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CAPTURE_DIR = PROJECT_ROOT / "data" / "derived" / "f3_capture"
WINDOW_MS = 80.0
FRONTAL_DEG = 5.0


def hemisphere_pair(spikes_ms, sides, n_frames: int, fps: float, window_ms: float):
    """프레임마다 (좌 반구 합, 우 반구 합) - 31차원을 **2차원으로 줄인** 특징."""
    from scripts.f3_detect import hemisphere_counts

    return [[left, right] for left, right in
            hemisphere_counts(spikes_ms, sides, n_frames, fps, window_ms)]


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    import numpy as np

    parser = argparse.ArgumentParser(description="[탐색] 해독기 차원과 전이 손실")
    parser.add_argument("--speed", type=float, default=10.0)
    parser.add_argument("--max_clips", type=int, default=432)
    parser.add_argument("--window_ms", type=float, default=WINDOW_MS)
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--capture-dir", dest="capture_dir", default=str(CAPTURE_DIR))
    parser.add_argument("--pilot-config", dest="pilot_config",
                        default=str(PROJECT_ROOT / "configs" / "F3_connectome.yaml"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_dimension_probe.json"))
    args = parser.parse_args(argv)

    from src.encoder import features as fe
    from src.encoder.features import DEFAULT_SETTINGS, CameraIntrinsics
    from src.eval import decoder as dec
    from src.eval.compare import encode_all, load_context
    from scripts.f3_alarm_timing import reading_row
    from scripts.f3_detect import circuit_spike_series, min_frames_for, per_cell_window_max
    from scripts.f3_fit_alarm import frame_labels, per_frame_features
    from scripts.f3_fit_decoder import clip_azimuth_deg

    ctx = load_context("dev", pilot_config=args.pilot_config)      # dev만 (규칙 11)
    settings = dict(DEFAULT_SETTINGS)
    settings.update(fe.CLOSED_LOOP_SETTINGS)
    dn_ids = [str(x) for x in ctx.neurons.loc[ctx.neurons["role"] == "output",
                                              "neuron_id"]]
    sides = {str(r["neuron_id"]): str(r["side"]) for r in
             ctx.neurons[["neuron_id", "side"]].to_dict("records")}
    started = time.monotonic()

    # ---- dev: 스파이크를 한 번만 구하고 두 차원으로 특징을 만든다 ----
    reports = encode_all(ctx)
    clip_ids = list(ctx.clip_ids)[:args.max_clips]
    fps = float(ctx.camera.fps)
    print(f"dev 클립 {len(clip_ids)}편 · {fps:.0f} fps · DN {len(dn_ids)}세포", flush=True)
    dev = {"alarm": {"31": [], "2": []}, "labels": [], "groups": [],
           "direction": {"31": [], "2": []}, "dir_labels": [], "dir_groups": []}
    dev_frames = {"31": {}, "2": {}}
    for cid in clip_ids:
        report = reports[cid]
        spikes = circuit_spike_series(ctx, report, ctx.edges, cid, dn_ids, fps)
        rows31 = per_frame_features(spikes, dn_ids, report.n_frames, fps, args.window_ms)
        rows2 = hemisphere_pair(spikes, sides, report.n_frames, fps, args.window_ms)
        labels = frame_labels(ctx.oracle[cid], report.n_frames, fps)
        dev["alarm"]["31"].extend(rows31)
        dev["alarm"]["2"].extend(rows2)
        dev["labels"].extend(labels)
        dev["groups"].extend([ctx.group_of[cid]] * len(labels))
        dev_frames["31"][cid] = rows31
        dev_frames["2"][cid] = rows2
        # 방향: 클립 하나당 특징 하나. 라벨은 **사전 등록한 적합과 똑같이**
        # 오라클 방위의 부호(`1 = az > 0`)다 - 인코더 방위로 바꾸면 D119의 부호
        # 약속이 어긋나 정확도가 0에 붙는다(그 실수를 한 번 했다).
        azimuth_deg = clip_azimuth_deg(ctx.oracle[cid])
        if np.isfinite(azimuth_deg) and abs(azimuth_deg) >= FRONTAL_DEG:
            dev["direction"]["31"].append(per_cell_window_max(spikes, dn_ids,
                                                              report.n_frames, fps,
                                                              args.window_ms))
            dev["direction"]["2"].append(list(np.max(np.asarray(rows2), axis=0)))
            dev["dir_labels"].append(1.0 if azimuth_deg > 0 else 0.0)
            dev["dir_groups"].append(ctx.group_of[cid])

    models: dict[str, dict] = {}
    for width in ("31", "2"):
        alarm_model = dec.fit_logistic(dev["alarm"][width], dev["labels"], seed=args.seed)
        cv = dec.group_cv_report(dev["alarm"][width], dev["labels"], dev["groups"],
                                 k=args.folds, seed=args.seed)
        alarm_model["cross_validation"] = {"accuracy": cv["accuracy"],
                                           "n_tested": cv["n_tested"]}
        direction_model = None
        if len(set(dev["dir_labels"])) > 1:
            direction_model = dec.fit_logistic(dev["direction"][width],
                                               dev["dir_labels"], seed=args.seed)
            dcv = dec.group_cv_report(dev["direction"][width], dev["dir_labels"],
                                      dev["dir_groups"], k=args.folds, seed=args.seed)
            direction_model["cross_validation"] = {"accuracy": dcv["accuracy"],
                                                   "n_tested": dcv["n_tested"]}
        models[width] = {"alarm": alarm_model, "direction": direction_model}
        print(f"  {width}차원: 경보 교차검증 {cv['accuracy']:.3f}"
              + (f" · 방향 교차검증 {direction_model['cross_validation']['accuracy']:.3f}"
                 if direction_model else " · 방향 적합 불가"), flush=True)

    # ---- 캡처 적용 ----
    manifest = json.loads((Path(args.capture_dir) /
                           f"manifest_{args.speed:.0f}ms.json").read_text(encoding="utf-8"))
    cap_fps = float(manifest["fps"])
    camera = CameraIntrinsics(width=160, height=fe.CLOSED_LOOP_ROWS, fx=120.0, fy=120.0,
                              cx=79.5, cy=59.5, fps=cap_fps)
    clips = manifest["clips"]
    ball_ids = [c["clip_id"] for c in clips if c["has_ball"]]
    null_ids = [c["clip_id"] for c in clips if not c["has_ball"]]
    by_id = {c["clip_id"]: c for c in clips}
    arrivals = {cid: float(by_id[cid]["pre_steps"] + by_id[cid]["flight_steps"])
                for cid in ball_ids}
    ceilings = {cid: float(by_id[cid]["flight_steps"]) / cap_fps for cid in ball_ids}
    cap = {"31": {}, "2": {}, "dir31": {}, "dir2": {}}
    for clip in clips:
        cid = clip["clip_id"]
        frames = fe.crop_for_closed_loop(np.load(PROJECT_ROOT / clip["path"]))
        report = fe.encode_frames(frames, camera=camera, settings=settings)
        spikes = circuit_spike_series(ctx, report, ctx.edges, cid, dn_ids, cap_fps)
        rows31 = per_frame_features(spikes, dn_ids, report.n_frames, cap_fps,
                                    args.window_ms)
        rows2 = hemisphere_pair(spikes, sides, report.n_frames, cap_fps, args.window_ms)
        cap["31"][cid] = [float(p) for p in
                          dec.predict_proba(models["31"]["alarm"], rows31)]
        cap["2"][cid] = [float(p) for p in
                         dec.predict_proba(models["2"]["alarm"], rows2)]
        cap["dir31"][cid] = per_cell_window_max(spikes, dn_ids, report.n_frames,
                                                cap_fps, args.window_ms)
        cap["dir2"][cid] = list(np.max(np.asarray(rows2), axis=0))

    rows = []
    min_frames = min_frames_for("circuit_pattern")
    for width in ("31", "2"):
        row = reading_row(cap[width], ball_ids, null_ids, arrivals, ceilings,
                          fps=cap_fps, min_frames=min_frames)
        direction = {"judged": 0, "correct": 0, "accuracy": None}
        model = models[width]["direction"]
        if model is not None:
            keys, truths = [], []
            for cid in ball_ids:
                bearing = float(by_id[cid]["bearing_deg"])
                if abs(bearing) < FRONTAL_DEG:
                    continue
                keys.append(cap[f"dir{width}"][cid])
                truths.append(1.0 if bearing < 0 else 0.0)
            if keys:
                predicted = dec.predict(model, keys)
                direction = {"judged": len(truths),
                             "correct": int(sum(float(p) == t for p, t
                                                in zip(predicted, truths))),
                             "accuracy": round(float(np.mean(
                                 [float(p) == t for p, t in zip(predicted, truths)])), 4)}
        row.update({"features": int(width), "detector": "circuit_pattern",
                    "dev_cv_alarm": models[width]["alarm"]["cross_validation"]["accuracy"],
                    "dev_cv_direction": (model["cross_validation"]["accuracy"]
                                         if model else None),
                    "capture_direction": direction})
        rows.append(row)
        print(f"  {width}차원 캡처: 경보율 {row['alarm_rate']} · 선행 중앙 "
              f"{row['lead_s']['median']} s · >=0.43 s "
              f"{row['lead_s']['fraction_ge_needed']} · 방향 "
              f"{direction['accuracy']}", flush=True)

    payload = {"stage": "f3_dimension_probe", "rows": rows,
               "status": "[탐색] 측정만. 주 결과가 아니다 (D162)",
               "n_dev_clips": len(clip_ids), "n_capture_ball": len(ball_ids),
               "n_capture_null": len(null_ids), "window_ms": args.window_ms,
               "capture_dir": str(args.capture_dir),
               "graph_version": ctx.graph_version,
               "runtime_s": time.monotonic() - started,
               "note": "② DN 패턴의 특징을 31차원(세포별)과 2차원(반구 합)으로 두고 "
                       "같은 절차(dev 적합 → 캡처 적용)로 돌린 결과. ⑥ GF 단독이 이미 "
                       "2차원이므로 '2차원 ②'가 올라가면 차원이 원인이라는 쪽이다"}
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    print(f"[dimension] -> {args.out}  ({payload['runtime_s'] / 60:.1f}분)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
