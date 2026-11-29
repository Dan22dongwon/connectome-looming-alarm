"""경보 해독기를 **dev에서** 감지기별로 적합한다 (D92·D122, 라벨 정의는 D129).

- 형태: 로지스틱 회귀 (`src/eval/decoder.py`) - 방향 해독기와 **같은 형태·같은 절차**
- 라벨(D129): 충돌이 있는 클립의 **접근 시작(pre-roll 이후)부터 끝까지 1**, 충돌 없는
  클립은 전 프레임 0. 프레임 단위다
- 입력: 감지기가 내놓는 양 그대로
  - `circuit_pattern` / `circuit_shuffled` : 출력 뉴런(DN) 세포별 창 발화 수
  - `circuit_gf`                           : GF 좌·우 창 발화 수
  - `engineered`                           : 공학식 신호(eta) 한 값
- 보고: 적합 정확도 · **군집 교차검증**(군집 = 자극 그룹) · 군집 부트스트랩 구간.
  ①(정답)·⑤(상수)는 감지기가 아니라 정의된 신호이므로 해독기가 없다
- **test 분할은 열지 않는다** (규칙 11)

경보 **시각**은 적합한 확률에 다른 감지기와 같은 보정·확정 규칙을 적용해 낸다. 그 적용은
로봇 캡처를 일치 결합으로 다시 뜬 뒤(D121) 한다 - 여기서는 적합까지만 한다.

    python scripts/f3_fit_alarm.py --max_clips 432
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def frame_labels(oracle_record, n_frames: int, fps: float) -> list[float]:
    """D129: 접근 진행 중이면 1, 아니면 0 (프레임 단위)."""
    collision = oracle_record.get("collision_time_s")
    if collision is None:
        return [0.0] * n_frames
    onset = float(oracle_record.get("pre_roll_s") or 0.0)
    return [1.0 if ((i + 1) / fps) >= onset else 0.0 for i in range(n_frames)]


def per_frame_features(spikes_ms, neuron_ids, n_frames: int, fps: float,
                       window_ms: float):
    """프레임마다 세포별 창 발화 수 벡터 (해독기 입력)."""
    import numpy as np

    rows = []
    times = {nid: np.asarray(spikes_ms.get(nid, []), dtype=float) for nid in neuron_ids}
    for i in range(n_frames):
        t_ms = 1000.0 * (i + 1) / fps
        rows.append([float(np.sum((times[nid] > t_ms - window_ms) & (times[nid] <= t_ms)))
                     for nid in neuron_ids])
    return rows


def lead_times(probabilities, oracle_by_clip, fps: float, *, ceiling: float,
               min_frames: int) -> dict:
    """적합한 확률에 **다른 감지기와 같은 보정·확정 규칙**을 적용해 선행 시간을 낸다.

    임계값은 **충돌 없는 클립**에서 헛경보율 <= ceiling이 되도록 잡고(다른 감지기와 같은
    절차), 접근 클립에서는 경보 시각과 충돌 시각의 차를 적는다. 선행 시간이 음수면
    늦은 경보다 - 지우지 않고 그대로 센다 (규칙 5).
    """
    import numpy as np

    from scripts.f3_detect import calibrate, first_crossing

    null_ids = [cid for cid, rec in oracle_by_clip.items()
                if rec.get("collision_time_s") is None and cid in probabilities]
    ball_ids = [cid for cid, rec in oracle_by_clip.items()
                if rec.get("collision_time_s") is not None and cid in probabilities]
    threshold = calibrate([probabilities[c] for c in null_ids], ceiling=ceiling,
                          min_frames=min_frames)
    leads, alarms, late = [], 0, 0
    for cid in ball_ids:
        frame = first_crossing(probabilities[cid], threshold, min_frames)
        if frame is None:
            continue
        alarms += 1
        lead = float(oracle_by_clip[cid]["collision_time_s"]) - (frame + 1) / fps
        leads.append(lead)
        if lead < 0:
            late += 1
    fa = sum(1 for cid in null_ids
             if first_crossing(probabilities[cid], threshold, min_frames) is not None)
    return {
        "threshold": round(float(threshold), 6),
        "n_approach": len(ball_ids), "n_null": len(null_ids),
        "alarm_rate": round(alarms / max(1, len(ball_ids)), 4),
        "false_alarm_rate": round(fa / max(1, len(null_ids)), 4),
        "lead_time_s": {
            "median": round(float(np.median(leads)), 4) if leads else None,
            "p25": round(float(np.percentile(leads, 25)), 4) if leads else None,
            "p75": round(float(np.percentile(leads, 75)), 4) if leads else None,
        },
        "n_late_alarms": late,
    }


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    import numpy as np

    parser = argparse.ArgumentParser(description="경보 해독기 적합 (dev)")
    parser.add_argument("--max_clips", type=int, default=432)
    parser.add_argument("--window_ms", type=float, default=80.0)
    parser.add_argument("--detectors",
                        default="circuit_pattern,circuit_gf,circuit_shuffled,engineered,"
                                "ttc_integrator")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--pilot-config", dest="pilot_config",
                        default=str(PROJECT_ROOT / "configs" / "F3_connectome.yaml"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_alarm_decoders.json"))
    args = parser.parse_args(argv)

    from src.connectome import shuffle as shuf
    from src.eval import decoder as dec
    from src.eval.compare import encode_all, load_context
    from scripts.f3_detect import circuit_spike_series, engineered_signal, window_signal

    ctx = load_context("dev", pilot_config=args.pilot_config)      # dev만 (규칙 11)
    print(f"그래프 {ctx.graph_version}: 뉴런 {len(ctx.neurons)} · 간선 {len(ctx.edges)}",
          flush=True)
    reports = encode_all(ctx)
    dn_ids = [str(x) for x in ctx.neurons.loc[ctx.neurons["role"] == "output",
                                              "neuron_id"]]
    gf_ids = [str(x) for x in ctx.neurons.loc[
        (ctx.neurons["role"] == "output") & (ctx.neurons["cell_type"] == "DNp01"),
        "neuron_id"]]
    edges_shuffled, shuffle_report = shuf.shuffle_edges(ctx.edges,
                                                        seed=int(ctx.pilot["seed"]))
    # ⑦ 후보(D163)는 GF 입력 간선 예산을 그대로 베낀 적분기다
    gf_in_edges = ctx.edges[ctx.edges["post_id"].astype(str).isin(gf_ids)]
    clip_ids = list(ctx.clip_ids)[:args.max_clips]
    fps = float(ctx.camera.fps)
    n_approach = sum(1 for cid in clip_ids
                     if ctx.oracle[cid].get("collision_time_s") is not None)
    print(f"dev 클립 {len(clip_ids)}편 (충돌 있는 클립 {n_approach}편) · {fps:.0f} fps",
          flush=True)

    models, started = {}, time.monotonic()
    for detector in [d for d in args.detectors.split(",") if d]:
        ids = gf_ids if detector == "circuit_gf" else dn_ids
        X, y, groups = [], [], []
        per_clip: dict[str, list] = {}
        for cid in clip_ids:
            report = reports[cid]
            labels = frame_labels(ctx.oracle[cid], report.n_frames, fps)
            if detector == "engineered":
                signal = engineered_signal(report)
                rows = [[v] for v in signal]
            elif detector == "ttc_integrator":
                # ⑦: 입력 1줄(1/TTC)을 세포 전부가 같이 보고 LIF 하나로 모인다.
                # 판독은 다른 감지기와 같은 창 발화 수다 (D163).
                from src.baselines import ttc_integrator as ti

                times = ti.spike_times_ms(report, {"half_saturation": 64.0},
                                          seed=int(ctx.pilot["seed"]),
                                          edges=gf_in_edges)
                rows = [[v] for v in window_signal({ti.OUTPUT_ID: times},
                                                    report.n_frames, fps,
                                                    args.window_ms)]
            else:
                edges = edges_shuffled if detector == "circuit_shuffled" else ctx.edges
                spikes = circuit_spike_series(ctx, report, edges, cid, ids, fps)
                rows = per_frame_features(spikes, ids, report.n_frames, fps,
                                          args.window_ms)
            X.extend(rows)
            y.extend(labels)
            groups.extend([ctx.group_of[cid]] * len(rows))
            per_clip[cid] = rows
        if len(set(y)) < 2:
            print(f"  {detector}: 라벨이 한 종류다 - 건너뛴다", flush=True)
            continue
        model = dec.fit_logistic(X, y, seed=args.seed)
        model["detector"] = detector
        model["fit_accuracy"] = dec.accuracy(model, X, y)
        model["n_frames"] = len(y)
        model["positive_share"] = round(float(np.mean(y)), 4)
        cv = dec.group_cv_report(X, y, groups, k=args.folds, seed=args.seed)
        tested_groups = [groups[i] for i in cv["tested_indices"]]
        cv["ci95"] = list(dec.cluster_bootstrap_ci(cv["correct_flags"], tested_groups,
                                                   seed=args.seed))
        cv.pop("tested_indices")
        cv.pop("correct_flags")
        model["cross_validation"] = cv
        model["n_groups"] = len(set(groups))
        # 정확도만으로는 "언제 울리나"를 알 수 없다 - 같은 보정·확정 규칙으로 선행 시간을 낸다
        from scripts.f3_detect import min_frames_for

        probabilities = {cid: [float(p) for p in dec.predict_proba(model, rows)]
                         for cid, rows in per_clip.items()}
        model["dev_alarm_timing"] = lead_times(
            probabilities, {cid: ctx.oracle[cid] for cid in per_clip}, fps,
            ceiling=0.20, min_frames=min_frames_for(detector))
        models[detector] = model
        timing = model["dev_alarm_timing"]
        print(f"  {detector}: 입력 {model['n_features']}차원 | 프레임 {model['n_frames']} "
              f"(양성 {model['positive_share']}) | 적합 {model['fit_accuracy']:.3f} "
              f"| 교차검증 {cv['accuracy']:.3f} {cv['ci95']} | 경보율 "
              f"{timing['alarm_rate']} 선행 중앙 {timing['lead_time_s']['median']} s "
              f"늦은 경보 {timing['n_late_alarms']}건", flush=True)

    payload = {"stage": "f3_fit_alarm", "split": "dev", "form": "logistic",
               "label_rule": "D129: 충돌 있는 클립의 접근 시작(pre-roll 이후)부터 끝까지 1",
               "window_ms": args.window_ms, "n_clips": len(clip_ids),
               "n_approach_clips": n_approach, "models": models,
               "graph_version": ctx.graph_version,
               "graph_hash": ctx.pilot["graph_hash"],
               "pilot_config": str(args.pilot_config),
               "n_output_neurons": len(dn_ids), "n_gf_neurons": len(gf_ids),
               "shuffle_report": shuffle_report.as_dict(),
               "runtime_s": time.monotonic() - started,
               "note": "[확실] 적합까지만 했다. 경보 시각 적용은 D121의 재촬영 캡처에서 "
                       "한다. ①·⑤는 감지기가 아니라 정의된 신호이므로 해독기가 없다"}
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    print(f"[alarm] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
