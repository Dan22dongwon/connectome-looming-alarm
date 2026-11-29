"""로봇 캡처로 적합한 해독기 (D295 보조 판독 · D296 적합 품질 검사).

**주 판독은 바뀌지 않는다** (D162·D292: dev 적합 해독기). 이 스크립트는 **보조 판독**을
위해 2차 **보정 캡처**(시드 20271101, 합동 1,536편)로 경보·방향 해독기를 다시 적합해
`f3_alarm_decoders.json`·`f3_decoders.json`과 **같은 꼴**의 파일로 적는다. 평가 장면
시드(20281101~05 · 20291101~05)와 서로소다 (D275).

**적합 품질 검사** (D296, 실험 C 결과를 보기 전에 정한 기준):

- 보정 캡처 안에서 **거리(층) 단위로 떼어 둔** 검증을 한다 - 층 하나를 빼고 적합한 뒤
  그 층에서 **방향 정답률**과 **경보 ≥0.43 비율**(FA ≤ 0.10, 두 분모)을 낸다.
- 떼어 둔 방향 정답률이 **0.70 미만**인 감지기는 보조 판독 결과에 `[불확실]`을 붙인다
  (판정은 하되 표시한다).

특징 계산은 `f3_alarm_timing`·`f3_decoder_asymmetry`와 **같은 함수**를 쓴다
(`per_frame_features` · `per_cell_window_max`) - 갈라지면 해독기가 폐루프와 다른 양을
읽게 된다.

    python scripts/f3_fit_robot_decoder.py \\
        --capture-dir data/derived/f3_capture_v5c_pooled --speed 10 \\
        --out-alarm reports/f3_alarm_decoders_robot_v5c.json \\
        --out-direction reports/f3_decoders_robot_v5c.json \\
        --out reports/f3_robot_decoder_fit.json
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DETECTORS = ("engineered", "circuit_gf", "circuit_pattern", "circuit_shuffled",
             "ttc_integrator")
#: D296의 문턱 - 떼어 둔 방향 정답률이 이보다 낮으면 `[불확실]`.
DIRECTION_GATE = 0.70
#: 보조 판독의 작동점 (D292).
FA_LEVEL = 0.10
FRONTAL_DEG = 5.0


def readout_report_row(plan: dict, alarm: dict, direction: dict | None,
                       capture: dict, quality: dict) -> dict:
    """판독 보고서 한 줄 (`f3_gf_readouts*.json`과 **같은 꼴**, D327).

    왜 같은 꼴이어야 하는가 `[확실]`: 폐루프 작업자는 등록된 다섯이 아닌 판독의
    해독기와 임계값을 **판독 보고서에서** 읽는다(`f3_detector_worker.decoders_for`).
    꼴이 다르면 작업자가 뜬 뒤에 죽는다.
    """
    return {"spec": {"name": plan["name"], "graph": plan["graph"],
                     "shuffle_seed": plan["shuffle_seed"], "reduce": plan["reduce"],
                     "label": plan["label"], "cell_type": plan["cell_type"],
                     "n_cells": plan["n_cells"], "n_features": plan["n_cells"],
                     "neuron_ids": list(plan["ids"])},
            "alarm": alarm, "direction": direction, "capture": capture,
            "quality": quality,
            "fit_source": "로봇 보정 캡처 (상단 55행) - 보조 판독 (D295·D296·D327)"}


def readout_plan(name: str, neurons) -> dict | None:
    """판독 이름을 **세포·그래프 계획**으로 푼다 (D327). 등록된 다섯이면 `None`.

    세포 집합과 그래프는 **`f3_readouts.spec`가 유일한 출처**다 `[확실]`(규칙 2) —
    이름에서 추측하지 않고, 등록되지 않은 섞기 시드는 그 함수가 멈춘다.

    지금 다루는 것은 **세포별(per_cell) 판독**뿐이다 — ⑥ 대 섞기 GF가 그 꼴이다.
    반구 합처럼 특징을 다르게 줄이는 판독은 **조용히 넘기지 않고 멈춘다**(규칙 5·6).
    """
    import sys as _sys

    if name in DETECTORS:
        return None
    from scripts import f3_readouts as ro

    spec = ro.spec(name, neurons)
    if spec.reduce != "per_cell":
        raise SystemExit(f"{name}: 이 스크립트는 세포별 판독만 적합한다 "
                         f"(받은 줄임꼴: {spec.reduce}) - 반구 합 판독은 특징을 "
                         f"다르게 줄여야 하므로 따로 등록한다")
    if spec.graph not in ("intact", "shuffled", "hemi_shuffled"):
        raise SystemExit(f"{name}: 모르는 그래프 {spec.graph!r}")
    return {"name": name, "graph": spec.graph, "ids": list(spec.ids),
            "reduce": spec.reduce, "shuffle_seed": spec.shuffle_seed,
            "label": spec.label, "cell_type": spec.cell_type,
            "n_cells": len(spec.ids)}


def edges_for_plan(plan: dict, ctx, shuf):
    """계획의 그래프에 맞는 간선. 섞기는 **등록된 함수**를 그대로 쓴다 (D229)."""
    if plan["graph"] == "intact":
        return ctx.edges
    if plan["graph"] == "shuffled":
        edges, _ = shuf.shuffle_edges(ctx.edges, seed=int(plan["shuffle_seed"]))
        return edges
    edges, _ = shuf.shuffle_edges_within_hemisphere(
        ctx.edges, seed=int(plan["shuffle_seed"]), scope_pre_types=("LC4", "LPLC2"))
    return edges


def direction_label(clip: dict) -> float | None:
    """`f3_decoder_asymmetry`와 같은 라벨: 1 = `bearing_deg < 0`. 정면 띠는 뺀다."""
    bearing = float(clip["bearing_deg"])
    if abs(bearing) < FRONTAL_DEG:
        return None
    return 1.0 if bearing < 0 else 0.0


def alarm_labels(clip: dict, n_frames: int) -> list[int]:
    """D129의 라벨: 공 클립은 발사부터 접촉까지 1, 무공은 전부 0."""
    if not clip.get("has_ball"):
        return [0] * n_frames
    start = int(clip["pre_steps"])
    end = min(n_frames, start + int(clip["flight_steps"]) + 1)
    return [1 if start <= i < end else 0 for i in range(n_frames)]


def layer_of(clip: dict) -> str:
    """합동 manifest의 층 꼬리표 (`source_tag`). 없으면 거리에서 만든다."""
    tag = clip.get("source_tag")
    if tag:
        return str(tag)
    distance = clip.get("distance_m")
    if distance is None:
        raise ValueError(f"층을 알 수 없다: {clip.get('clip_id')}")
    return "d" + f"{float(distance):.1f}".replace(".", "p")


#: 클립 이름에서 환경 번호를 뽑는다 (`f3_decoder_asymmetry`와 같은 꼴).
_ENV = re.compile(r"env(\d+)")


def group_of(clip: dict) -> str:
    """교차검증 **군집** = (층, 환경) - 자극 그룹 단위다 (D122의 군집 교차검증).

    층만으로 군집을 삼으면 군집이 넷뿐이라 5겹 검증이 안 된다. 층은 **떼기**에만
    쓴다(D296).
    """
    found = _ENV.search(str(clip.get("clip_id")))
    if not found:
        raise ValueError(f"클립 이름에 환경 번호가 없다: {clip.get('clip_id')}")
    return f"{layer_of(clip)}_env{found.group(1)}"


def fit_models(frame_rows, dir_rows, by_id, clip_ids, *, dec, seed: int, folds: int):
    """경보·방향 해독기를 한 묶음에서 적합한다. 군집 = 층."""
    X, y, g = [], [], []
    for cid in clip_ids:
        rows = frame_rows[cid]
        if rows is None:
            continue
        labels = alarm_labels(by_id[cid], len(rows))
        X.extend(rows)
        y.extend(labels)
        g.extend([group_of(by_id[cid])] * len(rows))
    alarm = None
    if len(set(y)) >= 2:
        alarm = dec.fit_logistic(X, y, seed=seed)
        cv = dec.group_cv_report(X, y, g, k=folds, seed=seed)
        cv.pop("tested_indices", None)
        cv.pop("correct_flags", None)
        alarm["cross_validation"] = cv
        alarm["fit_accuracy"] = dec.accuracy(alarm, X, y)
        alarm["n_frames"] = len(y)
        alarm["positive_share"] = round(sum(y) / len(y), 4)
    Xd, yd, gd = [], [], []
    for cid in clip_ids:
        label = direction_label(by_id[cid])
        if label is None or dir_rows.get(cid) is None or not by_id[cid]["has_ball"]:
            continue
        Xd.append(dir_rows[cid])
        yd.append(label)
        gd.append(group_of(by_id[cid]))
    direction = None
    if len(set(yd)) >= 2:
        direction = dec.fit_logistic(Xd, yd, seed=seed)
        cvd = dec.group_cv_report(Xd, yd, gd, k=folds, seed=seed)
        cvd.pop("tested_indices", None)
        cvd.pop("correct_flags", None)
        direction["cross_validation"] = cvd
        direction["fit_accuracy"] = dec.accuracy(direction, Xd, yd)
        direction["n_clips"] = len(yd)
    return alarm, direction


def direction_accuracy(model, dir_rows, by_id, clip_ids, *, dec) -> dict:
    """떼어 둔 층에서 방향 정답률 (정면 띠 제외, 공만). 분모를 그대로 적는다."""
    judged = correct = 0
    for cid in clip_ids:
        label = direction_label(by_id[cid])
        if label is None or dir_rows.get(cid) is None or not by_id[cid]["has_ball"]:
            continue
        judged += 1
        if float(dec.predict(model, [dir_rows[cid]])[0]) == label:
            correct += 1
    return {"judged": judged, "correct": correct,
            "accuracy": round(correct / judged, 4) if judged else None}


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    import numpy as np

    parser = argparse.ArgumentParser(description="로봇 캡처 적합 해독기 (D295·D296)")
    parser.add_argument("--capture-dir", dest="capture_dir", required=True)
    parser.add_argument("--speed", type=float, default=10.0)
    parser.add_argument("--detectors", default=",".join(DETECTORS))
    parser.add_argument("--window_ms", type=float, default=80.0)
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max_clips", type=int, default=None)
    parser.add_argument("--pilot-config", dest="pilot_config",
                        default=str(PROJECT_ROOT / "configs" / "F3_connectome.yaml"))
    parser.add_argument("--out-alarm", dest="out_alarm", required=True)
    parser.add_argument("--out-direction", dest="out_direction", required=True)
    parser.add_argument("--out", required=True, help="적합 품질 보고 (D296)")
    parser.add_argument("--out-readouts", dest="out_readouts", default=None,
                        help="판독 보고서(`f3_gf_readouts*.json`과 같은 꼴)를 쓸 곳. "
                             "등록된 다섯이 아닌 판독을 폐루프로 돌리려면 필요하다 "
                             "(작업자가 해독기·임계값을 이 파일에서 읽는다, D327)")
    args = parser.parse_args(argv)

    from src.connectome import shuffle as shuf
    from src.encoder import features as fe
    from src.encoder.features import DEFAULT_SETTINGS, CameraIntrinsics
    from src.eval import decoder as dec
    from src.eval.compare import load_context
    from scripts.f3_alarm_timing import (TTC_INTEGRATOR_HALF_SATURATION, reading_row)
    from scripts.f3_detect import (check_detector_names, circuit_spike_series,
                                   engineered_signal, min_frames_for,
                                   per_cell_window_max, window_signal)
    from scripts.f3_fit_alarm import per_frame_features

    wanted = [d for d in args.detectors.split(",") if d]
    registered = [d for d in wanted if d in DETECTORS]
    extra = [d for d in wanted if d not in DETECTORS]
    detectors = check_detector_names(registered) + extra
    ctx = load_context("dev", pilot_config=args.pilot_config)   # 그래프만 (규칙 11)
    plans = {name: readout_plan(name, ctx.neurons) for name in detectors}
    settings = dict(DEFAULT_SETTINGS)
    settings.update(fe.CLOSED_LOOP_SETTINGS)
    dn_ids = [str(x) for x in ctx.neurons.loc[ctx.neurons["role"] == "output",
                                              "neuron_id"]]
    gf_ids = [str(x) for x in ctx.neurons.loc[
        (ctx.neurons["role"] == "output") & (ctx.neurons["cell_type"] == "DNp01"),
        "neuron_id"]]
    edges_shuffled, _ = shuf.shuffle_edges(ctx.edges, seed=int(ctx.pilot["seed"]))
    gf_in_edges = ctx.edges[ctx.edges["post_id"].astype(str).isin(gf_ids)]

    manifest = json.loads((Path(args.capture_dir) /
                           f"manifest_{args.speed:.0f}ms.json").read_text(encoding="utf-8"))
    clips = manifest["clips"][:args.max_clips] if args.max_clips else manifest["clips"]
    fps = float(manifest["fps"])
    camera = CameraIntrinsics(width=160, height=fe.CLOSED_LOOP_ROWS, fx=120.0,
                              fy=120.0, cx=79.5, cy=59.5, fps=fps)
    by_id = {c["clip_id"]: c for c in clips}
    layers = sorted({layer_of(c) for c in clips})
    print(f"캡처 {len(clips)}편 · {fps:.0f} fps · 층 {layers}", flush=True)
    reports = {c["clip_id"]: fe.encode_frames(
        fe.crop_for_closed_loop(np.load(PROJECT_ROOT / c["path"])),
        camera=camera, settings=settings, clip_id=c["clip_id"]) for c in clips}
    all_ids = list(by_id)
    arrivals = {cid: float(by_id[cid]["pre_steps"] + by_id[cid]["flight_steps"])
                for cid in all_ids}
    ceilings = {cid: float(by_id[cid]["flight_steps"]) / fps for cid in all_ids}

    alarm_models: dict = {}
    direction_models: dict = {}
    quality: dict = {}
    readout_capture: dict = {}
    started = time.monotonic()
    for detector in detectors:
        plan = plans.get(detector)
        if plan is not None:
            ids = plan["ids"]
            edges = edges_for_plan(plan, ctx, shuf)
        else:
            ids = gf_ids if detector == "circuit_gf" else dn_ids
            edges = edges_shuffled if detector == "circuit_shuffled" else ctx.edges
        frame_rows, dir_rows, series = {}, {}, {}
        for cid in all_ids:
            report = reports[cid]
            if detector == "engineered":
                signal = engineered_signal(report)
                series[cid] = signal
                frame_rows[cid] = [[v] for v in signal]
                az = [f.azimuth_rad for f in report.features if f.detected]
                dir_rows[cid] = ([float(np.degrees(np.nanmean(az)))] if az else None)
            elif detector == "ttc_integrator":
                from src.baselines import ttc_integrator as ti

                times = ti.spike_times_ms(
                    report, {"half_saturation": TTC_INTEGRATOR_HALF_SATURATION},
                    seed=int(ctx.pilot["seed"]), edges=gf_in_edges)
                series[cid] = window_signal({ti.OUTPUT_ID: times}, report.n_frames,
                                            fps, args.window_ms)
                frame_rows[cid] = [[v] for v in series[cid]]
                az = [f.azimuth_rad for f in report.features if f.detected]
                dir_rows[cid] = ([float(np.degrees(np.nanmean(az)))] if az else None)
            else:
                spikes = circuit_spike_series(ctx, report, edges, cid, ids, fps)
                series[cid] = window_signal(spikes, report.n_frames, fps, args.window_ms)
                frame_rows[cid] = per_frame_features(spikes, ids, report.n_frames, fps,
                                                    args.window_ms)
                dir_rows[cid] = per_cell_window_max(spikes, ids, report.n_frames, fps,
                                                    args.window_ms)
        # ---- 전체 적합 (보조 판독이 쓰는 해독기) ----
        alarm, direction = fit_models(frame_rows, dir_rows, by_id, all_ids,
                                      dec=dec, seed=args.seed, folds=args.folds)
        if alarm is None:
            raise SystemExit(f"{detector}: 경보 라벨이 한 가지뿐이다 - 적합할 수 없다")
        alarm["detector"] = detector
        alarm_models[detector] = alarm
        if direction is not None:
            direction["detector"] = detector
            direction_models[detector] = direction
        # ---- 떼어 둔 층 검증 (D296) ----
        holdout = []
        for layer in layers:
            fit_ids = [cid for cid in all_ids if layer_of(by_id[cid]) != layer]
            test_ids = [cid for cid in all_ids if layer_of(by_id[cid]) == layer]
            a_fit, d_fit = fit_models(frame_rows, dir_rows, by_id, fit_ids,
                                      dec=dec, seed=args.seed, folds=args.folds)
            row = {"layer": layer, "n_fit": len(fit_ids), "n_test": len(test_ids)}
            if d_fit is not None:
                row["direction"] = direction_accuracy(d_fit, dir_rows, by_id, test_ids,
                                                      dec=dec)
            if a_fit is not None:
                proba = {cid: [float(p) for p in
                               dec.predict_proba(a_fit, frame_rows[cid])]
                         for cid in test_ids if frame_rows[cid] is not None}
                ball = [cid for cid in test_ids if by_id[cid]["has_ball"]]
                null = [cid for cid in test_ids if not by_id[cid]["has_ball"]]
                reading = reading_row(proba, ball, null, arrivals, ceilings, fps=fps,
                                      min_frames=min_frames_for(detector),
                                      ceiling=FA_LEVEL)
                row["alarm"] = {
                    "threshold": reading["threshold"],
                    "realized_fa": reading["false_alarm_rate"],
                    "alarm_rate": reading["alarm_rate"],
                    "fraction_ge_needed": reading["lead_s"]["fraction_ge_needed"],
                    "fraction_ge_needed_all_balls":
                        reading["lead_s"]["fraction_ge_needed_all_balls"],
                    "n_ball": reading["n_ball"], "n_null": reading["n_null"],
                }
            holdout.append(row)
        if plan is not None:
            # 보조 판독이 쓸 **캡처 임계값**을 전체 적합본으로 낸다 (FA <= 0.10)
            proba_all = {cid: [float(v) for v in dec.predict_proba(alarm,
                                                                   frame_rows[cid])]
                         for cid in all_ids if frame_rows[cid] is not None}
            ball_all = [cid for cid in all_ids if by_id[cid]["has_ball"]]
            null_all = [cid for cid in all_ids if not by_id[cid]["has_ball"]]
            readout_capture[detector] = reading_row(
                proba_all, ball_all, null_all, arrivals, ceilings, fps=fps,
                min_frames=min_frames_for(detector), ceiling=FA_LEVEL)
            readout_capture[detector]["fa_ceiling"] = float(FA_LEVEL)
        accs = [r["direction"]["accuracy"] for r in holdout
                if r.get("direction") and r["direction"]["accuracy"] is not None]
        worst = min(accs) if accs else None
        quality[detector] = {
            "holdout_by_layer": holdout,
            "direction_accuracy_min": worst,
            "direction_gate": DIRECTION_GATE,
            "mark": ("[불확실]" if (worst is None or worst < DIRECTION_GATE) else ""),
            "mark_reason": ("떼어 둔 층의 방향 정답률이 "
                            f"{DIRECTION_GATE:.2f} 미만이다 (D296)"
                            if (worst is None or worst < DIRECTION_GATE) else ""),
        }
        print(f"  {detector:>17s} 적합 정확도 {alarm['fit_accuracy']:.4f} · "
              f"떼어 둔 방향 최저 {worst} {quality[detector]['mark']}", flush=True)

    common = {"graph_version": ctx.pilot.get("graph_version"),
              "pilot_config": args.pilot_config,
              "n_output_neurons": len(dn_ids), "n_gf_neurons": len(gf_ids),
              "window_ms": args.window_ms, "n_clips": len(clips),
              "capture_dir": args.capture_dir, "seed": args.seed,
              "fit_source": "로봇 보정 캡처 (상단 55행)",
              "registered": "D295 · D296"}
    Path(args.out_alarm).write_text(json.dumps(
        {"stage": "f3_fit_robot_decoder", "form": "logistic",
         "label_rule": "D129", "models": alarm_models, **common,
         "note": "[확실] 보조 판독용 - 주 판독(dev 적합, D162)은 바뀌지 않는다"},
        ensure_ascii=False, indent=1), encoding="utf-8")
    Path(args.out_direction).write_text(json.dumps(
        {"stage": "f3_fit_robot_decoder", "form": "logistic",
         "frontal_excluded_deg": FRONTAL_DEG, "models": direction_models, **common,
         "note": "[확실] 보조 판독용 방향 해독기 - 정면 띠(±5°)는 적합에서 뺀다"},
        ensure_ascii=False, indent=1), encoding="utf-8")
    Path(args.out).write_text(json.dumps(
        {"stage": "f3_robot_decoder_fit", "quality": quality, "layers": layers,
         "runtime_s": time.monotonic() - started, **common,
         "note": "[확실] D296의 적합 품질 검사. 층 하나를 떼고 적합해 그 층에서 읽었다. "
                 "방향 정답률 0.70 미만이면 보조 판독에 [불확실]을 붙인다 - 기준은 "
                 "실험 C 결과를 보기 전에 정했고 바꾸지 않는다"},
        ensure_ascii=False, indent=1), encoding="utf-8")
    if args.out_readouts:
        rows = {}
        for detector, plan in plans.items():
            if plan is None:
                continue
            if detector not in readout_capture:
                raise SystemExit(f"{detector}: 캡처 임계값을 내지 못했다 - "
                                 f"판독 보고서를 쓰지 않는다 (규칙 5)")
            rows[detector] = readout_report_row(
                plan, alarm_models[detector], direction_models.get(detector),
                readout_capture[detector], quality[detector])
        if not rows:
            raise SystemExit("--out-readouts를 주었는데 판독이 하나도 없다 "
                             "(등록된 다섯은 이 파일에 넣지 않는다)")
        Path(args.out_readouts).write_text(json.dumps(
            {"stage": "f3_fit_robot_decoder", "registered": "D295 · D296 · D327",
             "form": "logistic", "split": "capture", "readouts": rows,
             "fa_ceiling": float(FA_LEVEL), **common,
             "note": "[확실] **보조 판독**(로봇 적합) 판독 보고서다. 주 판독은 dev "
                     "적합이고 `f3_gf_readouts*.json`에 따로 있다 - 섞지 않는다"},
            ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[robot-decoder] 판독 보고서 {len(rows)}줄 → {args.out_readouts}")
    print(f"[robot-decoder] {len(alarm_models)}개 경보 · {len(direction_models)}개 방향 "
          f"→ {args.out_alarm} · {args.out_direction} · {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
