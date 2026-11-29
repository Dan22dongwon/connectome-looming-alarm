"""경보 시점 불일치 조사 (사용자 지시 2026-10-22) — **자료 × 판독 2 × 2**로 가른다.

왜: D129(해독기 판독)의 선행 시간은 ② 0.283 s · ④ 0.150 s · ⑥ 0.133 s로 **필요
시간 0.43 s보다 짧다**. 그런데 보정 임계 판독(`f3_detect.json`)에서는 같은 감지기가
0.43 s 이상을 ②는 0.909 · ⑥ 0.833의 비율로 남긴다. 두 숫자가 다른 이유에는 후보가
둘 있다 - **자료**(dev 합성 클립 대 로봇 캡처)와 **판독**(해독기 확률 대 보정 임계).
섞여 있으면 어느 쪽인지 알 수 없으므로 네 칸을 **같은 약속**으로 전부 잰다.

같게 맞춘 것:

- 경보 규칙: 무공(비접근) 클립에서 헛경보율 <= 0.20이 되는 **가장 낮은 임계값**
  (`f3_detect.calibrate`), 확정 프레임 수는 `f3_detect.min_frames_for`(D126).
- 선행 시간: `(접촉 프레임 − 경보 프레임) / fps`. **f3_detect와 같은 약속**이다.
  `f3_fit_alarm.lead_times`는 경보 프레임에 +1을 더해 재므로 한 프레임(0.02 s)
  작게 나온다 - 그 차이도 열로 적는다.
- 상한: 그 클립에서 **원리적으로 가능한 최대 선행**(접근 시작 → 접촉). 선행 시간이
  짧은 것이 감지기 탓인지 **클립 길이 탓인지**를 가르는 열이다.

함께 재는 것 (⑦ 제안의 근거, 사용자 지시): `ttc_integrator`는 E0에서 AUC가 가장
높았던 **단순 적분** 대조다(0.9148 대 공학식 0.8390). F-3의 ④는 `lplc2_functional`
이므로 "회로의 시점 우위가 배선 구조 때문인가, 적분 성질 때문인가"를 가르지 못한다.
여기서는 **같은 절차로 측정만** 한다 - 학습 추가는 사용자 승인 사항이다.

대리 신호가 아니라 **측정**이고, test 분할은 열지 않는다 (규칙 11).

    python scripts/f3_alarm_timing.py --datasets dev,capture
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CAPTURE_DIR = PROJECT_ROOT / "data" / "derived" / "f3_capture"
NEEDED_S = 0.43
FA_CEILING = 0.20
WINDOW_MS = 80.0
#: ⑦ 후보의 입력 반포화 상수 - E0에서 고른 값 (`results/e0/roc_dev.json`)
TTC_INTEGRATOR_HALF_SATURATION = 64.0
DETECTORS = ("circuit_pattern", "circuit_gf", "circuit_shuffled", "engineered",
             "ttc_integrator")


def lead_summary(leads, *, needed_s: float = NEEDED_S) -> dict:
    """선행 시간 묶음 요약. 늦은 경보(음수)는 **지우지 않고** 센다 (규칙 5)."""
    import numpy as np

    if not leads:
        return {"median": None, "p25": None, "p75": None,
                "fraction_ge_needed": None, "n_late": 0, "n": 0}
    array = np.asarray(leads, dtype=float)
    return {"median": round(float(np.median(array)), 4),
            "p25": round(float(np.percentile(array, 25)), 4),
            "p75": round(float(np.percentile(array, 75)), 4),
            "fraction_ge_needed": round(float(np.mean(array >= needed_s)), 4),
            "n_late": int(np.sum(array < 0)), "n": int(array.size)}


def reading_row(series_by_clip, ball_ids, null_ids, arrivals, ceilings, *, fps: float,
                min_frames: int, threshold=None, ceiling: float | None = None) -> dict:
    """한 판독의 한 칸. `threshold`를 주면 **그 임계값을 그대로** 쓴다(자료 전이).

    `ceiling`을 주면 **그 헛경보 천장**에서 보정한다 (D310): 실험 C의 주 판독이
    FA ≤ 0.10이므로 층별 성적·클립 기록도 같은 작동점에서 나와야 한다. 기본값은
    등록 천장(`FA_CEILING` = 0.20)이라 기존 표의 숫자는 바뀌지 않는다.
    """
    import numpy as np

    from scripts.f3_detect import calibrate, first_crossing

    null_series = [series_by_clip[cid] for cid in null_ids]
    wanted = FA_CEILING if ceiling is None else float(ceiling)
    used = (calibrate(null_series, ceiling=wanted, min_frames=min_frames)
            if threshold is None else float(threshold))
    leads, leads_plus_one, alarms = [], [], 0
    for cid in ball_ids:
        frame = first_crossing(series_by_clip[cid], used, min_frames)
        if frame is None:
            continue
        alarms += 1
        leads.append((arrivals[cid] - frame) / fps)
        leads_plus_one.append((arrivals[cid] - frame - 1) / fps)
    fa = sum(1 for cid in null_ids
             if first_crossing(series_by_clip[cid], used, min_frames) is not None)
    summary = lead_summary(leads)
    # D298 (가): `fraction_ge_needed`는 **경보가 난 공만** 분모다. 경보를 적게
    # 울리는 감지기가 유리해지므로(규칙 5) **공 전체 분모**를 함께 적는다.
    # 기존 칸은 그대로 두어 앞선 표의 숫자가 바뀌지 않게 한다.
    n_ball_total = len(ball_ids)
    useful = sum(1 for value in leads if value >= NEEDED_S)
    summary["n_ball_denominator"] = n_ball_total
    summary["fraction_ge_needed_all_balls"] = (
        round(useful / n_ball_total, 4) if n_ball_total else None)
    summary["denominators"] = (
        "[확실] `fraction_ge_needed`는 **경보가 난 공**이 분모이고 "
        "`fraction_ge_needed_all_balls`는 **공 전체**가 분모다 (D298 (가)). "
        "둘의 관계는 공전체 = 경보기준 × 경보율이다")
    row = {"threshold": round(float(used), 6),
           # 천장이 **등록값**(FA_CEILING)이면 꼬리표를 붙이지 않는다 - 앞선 표의
           # `threshold_source` 문구가 바뀌면 안 된다. 다른 천장만 적는다 (D310).
           "threshold_source": ("자료 전이 (dev 보정값 그대로)" if threshold is not None
                               else "이 자료에서 보정"
                               if abs(wanted - FA_CEILING) < 1e-12
                               else f"이 자료에서 보정 (헛경보 천장 {wanted:.2f})"),
           "n_ball": len(ball_ids), "n_null": len(null_ids),
           "alarm_rate": round(alarms / max(1, len(ball_ids)), 4),
           "false_alarm_rate": round(fa / max(1, len(null_ids)), 4),
           "lead_s": summary,
           "lead_median_plus_one_frame":
               round(float(np.median(leads_plus_one)), 4) if leads_plus_one else None,
           "ceiling_s": {"median": round(float(np.median(
               [ceilings[cid] for cid in ball_ids])), 4) if ball_ids else None},
           "min_frames": int(min_frames)}
    return row


#: D116이 등록한 네 헛경보 기준점 - `f3_detect`의 `--fa-levels` 기본값과 같다
FA_LEVELS = (0.0, 0.05, 0.10, 0.20)


def fa_level_rows(series_by_clip, ball_ids, null_ids, arrivals, ceilings, *,
                  fps: float, min_frames: int, levels=FA_LEVELS) -> list[dict]:
    """**같은 헛경보 기준점**마다 임계를 다시 잡아 한 줄씩 (D116 · D289).

    각 기준점에서 `calibrate`를 **그 천장으로** 돌린다 - 감지기마다 격자 계단이 달라
    실현 헛경보가 천장보다 낮게 떨어질 수 있고, 그 값도 줄에 적는다. 천장을 못 맞추면
    `reached: False`로 적고 **빈 칸을 만들지 않는다** (규칙 5).
    """
    from scripts.f3_detect import calibrate

    null_series = [series_by_clip[cid] for cid in null_ids]
    rows = []
    for level in levels:
        used = calibrate(null_series, ceiling=float(level), min_frames=min_frames)
        row = reading_row(series_by_clip, ball_ids, null_ids, arrivals, ceilings,
                          fps=fps, min_frames=min_frames, threshold=used)
        row["fa_level"] = float(level)
        row["reached"] = bool(row["false_alarm_rate"] <= float(level))
        row["threshold_source"] = f"헛경보 기준점 {float(level):.2f}에서 보정 (D116)"
        rows.append(row)
    return rows


def source_rows(series_by_clip, ball_ids, null_ids, arrivals, ceilings, source_by_clip,
                *, fps: float, min_frames: int, threshold: float) -> list[dict]:
    """**임계 하나**(합동)를 층마다 갈라 센다 (D275 · D291).

    층마다 임계를 다시 잡지 않는다 - 그러면 감지기가 발사 거리를 미리 아는 셈이다.
    """
    tags = sorted({source_by_clip[cid] for cid in list(ball_ids) + list(null_ids)
                   if cid in source_by_clip})
    rows = []
    for tag in tags:
        balls = [c for c in ball_ids if source_by_clip.get(c) == tag]
        nulls = [c for c in null_ids if source_by_clip.get(c) == tag]
        row = reading_row(series_by_clip, balls, nulls, arrivals, ceilings,
                          fps=fps, min_frames=min_frames, threshold=threshold)
        row["source_tag"] = tag
        row["threshold_source"] = "합동 임계를 층에 그대로 적용 (D275)"
        rows.append(row)
    return rows


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    import numpy as np

    parser = argparse.ArgumentParser(description="경보 시점 - 자료 × 판독")
    parser.add_argument("--datasets", default="dev,capture")
    parser.add_argument("--detectors", default=",".join(DETECTORS))
    parser.add_argument("--speed", type=float, default=10.0, help="캡처 속도")
    parser.add_argument("--max_clips", type=int, default=None)
    parser.add_argument("--capture-dir", dest="capture_dir",
                        default=str(CAPTURE_DIR),
                        help="캡처 폴더 (D121 재촬영은 다른 폴더에 있다)")
    parser.add_argument("--window_ms", type=float, default=WINDOW_MS)
    parser.add_argument("--alarm-decoders", dest="alarm_decoders",
                        default=str(PROJECT_ROOT / "reports" / "f3_alarm_decoders.json"))
    parser.add_argument("--pilot-config", dest="pilot_config",
                        default=str(PROJECT_ROOT / "configs" / "F3_connectome.yaml"))
    parser.add_argument("--dump-clips", dest="dump_clips", default=None,
                        help="클립별 기록(대리 분포의 재료, D164)을 쓸 경로. "
                             "로봇 캡처 + **주 판독**(D162) 기준이다")
    parser.add_argument("--decoders", default=str(PROJECT_ROOT / "reports" / "f3_decoders.json"),
                        help="방향 해독기 (클립별 기록의 방향 맞음/틀림에 쓴다)")
    parser.add_argument("--fa-levels", dest="fa_levels", default=None,
                        help="같은 헛경보 기준점 쓸기 (D116, 예: 0.0,0.05,0.10,0.20). "
                             "주 작동점은 바뀌지 않고 `fa_sweeps`가 더 붙는다")
    parser.add_argument("--main-fa-ceiling", dest="main_fa_ceiling", type=float,
                        default=None,
                        help="주 작동점을 이 헛경보 천장에서 잡는다 (D310, 예: 0.10). "
                             "기본값은 등록 천장 0.20이다")
    parser.add_argument("--by-source", dest="by_source", action="store_true",
                        help="합친 캡처(D275)에서 **합동 임계 그대로** 층별 성적을 낸다")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_alarm_timing.json"))
    args = parser.parse_args(argv)

    from src.connectome import shuffle as shuf
    from src.encoder import features as fe
    from src.encoder.features import DEFAULT_SETTINGS, CameraIntrinsics
    from src.eval import decoder as dec
    from src.eval.compare import encode_all, load_context
    from scripts.f3_detect import (circuit_spike_series, engineered_direction,
                                   engineered_signal, min_frames_for, window_signal)
    from scripts.f3_fit_alarm import per_frame_features

    bundle = json.loads(Path(args.alarm_decoders).read_text(encoding="utf-8"))
    alarm_models = bundle["models"]
    ctx = load_context("dev", pilot_config=args.pilot_config)       # dev만 (규칙 11)
    settings = dict(DEFAULT_SETTINGS)
    settings.update(fe.CLOSED_LOOP_SETTINGS)        # 인코더 v3 (D109)
    dn_ids = [str(x) for x in ctx.neurons.loc[ctx.neurons["role"] == "output",
                                              "neuron_id"]]
    gf_ids = [str(x) for x in ctx.neurons.loc[
        (ctx.neurons["role"] == "output") & (ctx.neurons["cell_type"] == "DNp01"),
        "neuron_id"]]
    edges_shuffled, _ = shuf.shuffle_edges(ctx.edges, seed=int(ctx.pilot["seed"]))
    gf_in_edges = ctx.edges[ctx.edges["post_id"].astype(str).isin(gf_ids)]
    detectors = [d for d in args.detectors.split(",") if d]
    datasets = [d for d in args.datasets.split(",") if d]
    print(f"그래프 {ctx.graph_version}: DN {len(dn_ids)} (GF {len(gf_ids)}) · "
          f"GF 입력 간선 {len(gf_in_edges)}", flush=True)

    direction_models = {}
    if args.dump_clips:
        direction_models = json.loads(
            Path(args.decoders).read_text(encoding="utf-8"))["models"]
    clip_records: list[dict] = []
    fa_levels = tuple(float(x) for x in args.fa_levels.split(",")) if args.fa_levels else ()
    fa_sweeps: list[dict] = []
    by_source_rows: list[dict] = []
    source_by_clip: dict[str, str] = {}
    rows, dataset_info, started = [], {}, time.monotonic()
    dev_thresholds: dict[tuple[str, str], float] = {}
    for dataset in datasets:
        # ---- 클립 모으기: 인코더 보고 · 접촉 프레임 · 상한 ----
        if dataset == "dev":
            fps = float(ctx.camera.fps)
            clip_ids = list(ctx.clip_ids)[:args.max_clips]
            reports = {cid: r for cid, r in encode_all(ctx).items() if cid in clip_ids}
            ball_ids = [cid for cid in clip_ids
                        if ctx.oracle[cid].get("collision_time_s") is not None]
            null_ids = [cid for cid in clip_ids if cid not in set(ball_ids)]
            arrivals = {cid: float(ctx.oracle[cid]["collision_time_s"]) * fps
                        for cid in ball_ids}
            ceilings = {cid: float(ctx.oracle[cid]["collision_time_s"])
                        - float(ctx.oracle[cid].get("pre_roll_s") or 0.0)
                        for cid in ball_ids}
            source = f"dev 합성 클립 (E0 자극), {len(clip_ids)}편"
        elif dataset == "capture":
            manifest = json.loads(
                (Path(args.capture_dir) / f"manifest_{args.speed:.0f}ms.json")
                .read_text(encoding="utf-8"))
            fps = float(manifest["fps"])
            camera = CameraIntrinsics(width=160, height=fe.CLOSED_LOOP_ROWS, fx=120.0,
                                      fy=120.0, cx=79.5, cy=59.5, fps=fps)
            clips = manifest["clips"][:args.max_clips] if args.max_clips \
                else manifest["clips"]
            reports = {c["clip_id"]: fe.encode_frames(
                fe.crop_for_closed_loop(np.load(PROJECT_ROOT / c["path"])),
                camera=camera, settings=settings, clip_id=c["clip_id"]) for c in clips}
            ball_ids = [c["clip_id"] for c in clips if c["has_ball"]]
            null_ids = [c["clip_id"] for c in clips if not c["has_ball"]]
            by_id = {c["clip_id"]: c for c in clips}
            arrivals = {cid: float(by_id[cid]["pre_steps"] + by_id[cid]["flight_steps"])
                        for cid in ball_ids}
            # 상한: 공이 날아오는 시간 전체 (발사 → 접촉)
            ceilings = {cid: float(by_id[cid]["flight_steps"]) / fps for cid in ball_ids}
            # 합친 캡처(D275)는 클립마다 층 꼬리표를 들고 있다 - 층별 성적에 쓴다
            source_by_clip = {c["clip_id"]: str(c.get("source_tag")
                                                or c.get("distance_m") or "")
                              for c in clips if c.get("source_tag") or c.get("distance_m")}
            source = (f"로봇 캡처 {args.speed:.0f} m/s, {len(clips)}편 "
                      f"(결합 {manifest.get('coupling', '독립 (D121 재촬영 전)')}"
                      f" · {Path(args.capture_dir).name})")
        else:
            raise SystemExit(f"모르는 자료: {dataset}")
        clip_ids_all = list(reports)
        dataset_info[dataset] = {
            "source": source, "fps": fps, "n_ball": len(ball_ids),
            "n_null": len(null_ids),
            "ceiling_median_s": round(float(np.median([ceilings[c] for c in ball_ids])), 4)
            if ball_ids else None,
            "ceiling_p25_s": round(float(np.percentile([ceilings[c] for c in ball_ids], 25)), 4)
            if ball_ids else None,
            "fraction_ceiling_ge_needed": round(float(np.mean(
                [ceilings[c] >= NEEDED_S for c in ball_ids])), 4) if ball_ids else None,
            "frames_median": int(np.median([reports[c].n_frames for c in clip_ids_all])),
        }
        print(f"[{dataset}] {source} · {fps:.0f} fps · 공 {len(ball_ids)} / "
              f"무공 {len(null_ids)} · 상한 중앙 "
              f"{dataset_info[dataset]['ceiling_median_s']} s", flush=True)

        for detector in detectors:
            threshold_series, decoder_series = {}, {}
            for cid in clip_ids_all:
                report = reports[cid]
                if detector == "engineered":
                    signal = engineered_signal(report)
                    threshold_series[cid] = signal
                    features = [[v] for v in signal]
                elif detector == "ttc_integrator":
                    from src.baselines import ttc_integrator as ti

                    times = ti.spike_times_ms(
                        report, {"half_saturation": TTC_INTEGRATOR_HALF_SATURATION},
                        seed=int(ctx.pilot["seed"]), edges=gf_in_edges)
                    threshold_series[cid] = window_signal({ti.OUTPUT_ID: times},
                                                          report.n_frames, fps,
                                                          args.window_ms)
                    # ⑦도 다른 감지기와 같은 절차로 해독기를 적합했다(D163) -
                    # 특징은 그 창 발화 수 한 값이다
                    features = [[v] for v in threshold_series[cid]]
                else:
                    ids = gf_ids if detector == "circuit_gf" else dn_ids
                    edges = edges_shuffled if detector == "circuit_shuffled" else ctx.edges
                    spikes = circuit_spike_series(ctx, report, edges, cid, ids, fps)
                    threshold_series[cid] = window_signal(spikes, report.n_frames, fps,
                                                          args.window_ms)
                    features = per_frame_features(spikes, ids, report.n_frames, fps,
                                                  args.window_ms)
                if features is not None and detector in alarm_models:
                    decoder_series[cid] = [float(p) for p in
                                           dec.predict_proba(alarm_models[detector],
                                                             features)]
            min_frames = min_frames_for(detector)
            threshold_row = reading_row(threshold_series, ball_ids, null_ids, arrivals,
                                        ceilings, fps=fps, min_frames=min_frames,
                                        ceiling=args.main_fa_ceiling)
            threshold_row.update({"dataset": dataset, "detector": detector,
                                  "reading": "보정 임계"})
            rows.append(threshold_row)
            row = threshold_row
            print(f"  {detector:>17s} 보정 임계: 경보율 {row['alarm_rate']} · 선행 중앙 "
                  f"{row['lead_s']['median']} s · >=0.43 s "
                  f"{row['lead_s']['fraction_ge_needed']} · 헛경보 "
                  f"{row['false_alarm_rate']}", flush=True)
            if decoder_series:
                row = reading_row(decoder_series, ball_ids, null_ids, arrivals, ceilings,
                                  fps=fps, min_frames=min_frames,
                                  ceiling=args.main_fa_ceiling)
                row.update({"dataset": dataset, "detector": detector,
                            "reading": "해독기 확률"})
                rows.append(row)
                if dataset == "dev":
                    dev_thresholds[(detector, "해독기 확률")] = row["threshold"]
                elif (detector, "해독기 확률") in dev_thresholds:
                    transferred = reading_row(
                        decoder_series, ball_ids, null_ids, arrivals, ceilings, fps=fps,
                        min_frames=min_frames,
                        threshold=dev_thresholds[(detector, "해독기 확률")])
                    transferred.update({"dataset": dataset, "detector": detector,
                                        "reading": "해독기 확률 (dev 임계 전이)"})
                    rows.append(transferred)
                print(f"  {detector:>17s} 해독기  : 경보율 {row['alarm_rate']} · 선행 중앙 "
                      f"{row['lead_s']['median']} s · >=0.43 s "
                      f"{row['lead_s']['fraction_ge_needed']} · 헛경보 "
                      f"{row['false_alarm_rate']}", flush=True)
            # ---- D116 기준점 쓸기 + D275 층별 (주 작동점은 그대로 둔다) ----
            for reading, series_map in (("보정 임계", threshold_series),
                                        ("해독기 확률", decoder_series)):
                if not series_map:
                    continue
                if fa_levels:
                    for swept in fa_level_rows(series_map, ball_ids, null_ids, arrivals,
                                               ceilings, fps=fps, min_frames=min_frames,
                                               levels=fa_levels):
                        swept.update({"dataset": dataset, "detector": detector,
                                      "reading": reading})
                        fa_sweeps.append(swept)
                if args.by_source and source_by_clip:
                    main_row = next(r for r in rows if r["dataset"] == dataset
                                    and r["detector"] == detector
                                    and r["reading"] == reading)
                    for part in source_rows(series_map, ball_ids, null_ids, arrivals,
                                            ceilings, source_by_clip, fps=fps,
                                            min_frames=min_frames,
                                            threshold=main_row["threshold"]):
                        part.update({"dataset": dataset, "detector": detector,
                                     "reading": reading})
                        by_source_rows.append(part)
            if fa_levels:
                shown = [r for r in fa_sweeps if r["detector"] == detector
                         and r["dataset"] == dataset and r["reading"] == "해독기 확률"]
                if shown:
                    print("    같은 FA에서: " + " | ".join(
                        f"≤{r['fa_level']:.2f} 임계 {r['threshold']:.6f} 경보 "
                        f"{r['alarm_rate']:.3f} ≥0.43 {r['lead_s']['fraction_ge_needed']}"
                        for r in shown), flush=True)
            # ---- 클립별 기록 (대리 분포의 재료, D164) ----
            if args.dump_clips and dataset == "capture":
                from scripts.f3_detect import first_crossing
                from scripts.f3_detect import per_cell_window_max

                # 주 판독은 해독기다(D162). ⑦은 해독기가 없으므로 임계 판독으로 적고
                # 그 사실을 행에 적는다 (규칙 5: 빈 칸을 조용히 만들지 않는다).
                main_series = decoder_series or threshold_series
                main_reading = "해독기 확률" if decoder_series else "보정 임계"
                main_row = next(r for r in rows if r["dataset"] == "capture"
                                and r["detector"] == detector
                                and r["reading"] == main_reading)
                # 방향: ⑦은 ④와 같은 덩어리 방위 판독을 쓴다 (D163)
                direction_key = "engineered" if detector == "ttc_integrator" else detector
                direction_model = direction_models.get(direction_key)
                for cid in clip_ids_all:
                    clip = by_id[cid]
                    frame = first_crossing(main_series[cid], main_row["threshold"],
                                           min_frames)
                    record = {
                        "detector": detector, "clip_id": cid,
                        "movement_state": str(clip["movement_state"]),
                        "has_ball": bool(clip["has_ball"]),
                        "alarmed": frame is not None,
                        "reading": main_reading,
                        "bearing_deg": float(clip["bearing_deg"]),
                        "frontal": abs(float(clip["bearing_deg"])) < 5.0,
                    }
                    if frame is not None and clip["has_ball"]:
                        record["remaining_s"] = round((arrivals[cid] - frame) / fps, 4)
                    else:
                        record["remaining_s"] = None
                    if (not clip["has_ball"]) and frame is not None \
                            and direction_model is not None:
                        # 헛경보가 **어느 쪽**을 가리켰나. 대리 신호는 그 분포를
                        # 흉내 내야 한다 - 무작위라고 가정하면 실제보다 쉬워진다.
                        report = reports[cid]
                        if direction_key == "engineered":
                            causal = [f.azimuth_rad for f in report.features[:frame + 1]
                                      if f.detected]
                            feature = ([float(np.degrees(np.nanmean(causal)))]
                                       if causal else None)
                        else:
                            ids = gf_ids if detector == "circuit_gf" else dn_ids
                            edges = (edges_shuffled if detector == "circuit_shuffled"
                                     else ctx.edges)
                            feature = per_cell_window_max(
                                circuit_spike_series(ctx, report, edges, cid, ids, fps),
                                ids, report.n_frames, fps, args.window_ms,
                                until_frame=frame)
                        if feature is not None:
                            predicted = float(dec.predict(direction_model,
                                                          [feature])[0])
                            # 해독기 라벨 1 = bearing_deg < 0 → 신호의 쪽은 −1이다
                            record["false_alarm_side"] = -1.0 if predicted >= 0.5 else 1.0
                    if clip["has_ball"] and direction_model is not None:
                        report = reports[cid]
                        if direction_key == "engineered":
                            # ④·⑦의 방향 특징은 검출 프레임의 평균 방위다. 인과판은
                            # **경보 프레임까지의** 평균이다 (D167).
                            seen = [f.azimuth_rad for f in report.features if f.detected]
                            causal = [f.azimuth_rad for f in report.features[:
                                      (frame + 1 if frame is not None else None)]
                                      if f.detected]
                            feature = ([float(np.degrees(np.nanmean(causal)))]
                                       if causal else None)
                            feature_clip = ([float(np.degrees(np.nanmean(seen)))]
                                            if seen else None)
                            feature_clip = feature
                        else:
                            ids = gf_ids if detector == "circuit_gf" else dn_ids
                            edges = (edges_shuffled if detector == "circuit_shuffled"
                                     else ctx.edges)
                            spikes_here = circuit_spike_series(ctx, report, edges, cid,
                                                               ids, fps)
                            # **인과 누적 최댓값**(경보 프레임까지)이 주 특징이다 (D167).
                            # 클립 전체 최댓값은 경보 뒤 프레임까지 쓰므로 비인과적이고,
                            # 사전 등록 값과의 비교를 위해 **함께** 적는다.
                            feature = per_cell_window_max(
                                spikes_here, ids, report.n_frames, fps, args.window_ms,
                                until_frame=frame)
                            feature_clip = per_cell_window_max(
                                spikes_here, ids, report.n_frames, fps, args.window_ms)
                        if feature is None:
                            record["direction_correct"] = False
                            record["direction_note"] = "검출된 프레임이 없다"
                        else:
                            # 해독기 라벨은 영상 방위 틀이고 bearing_deg는 반대다 (D119)
                            truth = 1.0 if float(clip["bearing_deg"]) < 0 else 0.0
                            predicted_side = float(dec.predict(direction_model,
                                                                [feature])[0])
                            record["reported_side"] = (-1.0 if predicted_side >= 0.5
                                                       else 1.0)
                            record["direction_correct"] = bool(predicted_side == truth)
                            record["direction_correct_clip_max"] = (
                                bool(dec.predict(direction_model, [feature_clip])[0]
                                     == truth) if feature_clip is not None else None)
                            record["direction_feature"] = (
                                "인과 누적 최댓값 (경보 프레임까지, D167)")
                    else:
                        record["direction_correct"] = False
                    clip_records.append(record)

            # ⑦ 후보는 방향 판독이 없다 - ④와 같은 덩어리 방위를 쓴다고 적어 둔다
            if detector == "ttc_integrator" and dataset == "capture":
                from scripts.f3_detect import first_crossing

                correct = judged = 0
                for cid in ball_ids:
                    frame = first_crossing(threshold_series[cid],
                                           threshold_row["threshold"], min_frames)
                    bearing = float(by_id[cid]["bearing_deg"])
                    if frame is None or abs(bearing) < 5.0:
                        continue
                    guess = engineered_direction(reports[cid])[frame]
                    judged += 1
                    correct += 1 if guess == (1.0 if bearing > 0 else -1.0) else 0
                dataset_info["ttc_integrator_direction"] = {
                    "rule": "④와 같은 덩어리 방위 판독 (적분기는 공간 구조가 없다)",
                    "n_judged": judged,
                    "accuracy": round(correct / judged, 4) if judged else None,
                    "frontal_excluded_deg": 5.0}

    payload = {
        "stage": "f3_alarm_timing", "rows": rows, "datasets": dataset_info,
        "needed_s": NEEDED_S, "fa_ceiling": FA_CEILING, "window_ms": args.window_ms,
        "fa_levels": list(fa_levels), "fa_sweeps": fa_sweeps,
        "main_fa_ceiling": args.main_fa_ceiling,
        "by_source_rows": by_source_rows,
        "lead_convention": "(접촉 프레임 − 경보 프레임) / fps (f3_detect와 같다). "
                           "f3_fit_alarm은 경보 프레임 + 1로 재므로 0.02 s 작다",
        "alarm_decoders": str(args.alarm_decoders),
        "ttc_integrator": {"half_saturation": TTC_INTEGRATOR_HALF_SATURATION,
                           "edges": int(len(gf_in_edges)),
                           "synapses": float(gf_in_edges["synapse_count"].sum()),
                           "note": "E0 AUC 최고 모델(0.9148)을 F-3 그래프의 GF 입력 "
                                   "간선 예산으로 다시 만든 것. 해독기는 아직 적합하지 "
                                   "않았다 - 보정 임계 판독만이다"},
        "graph_version": ctx.graph_version, "graph_hash": ctx.pilot["graph_hash"],
        "runtime_s": time.monotonic() - started,
        "note": "[확실] 측정만. 사전 등록(D122·D129)을 바꾸지 않았다 - 선택지는 "
                "사용자 결정 사항이다. test 분할은 열지 않았다",
    }
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    if args.dump_clips:
        Path(args.dump_clips).write_text(json.dumps(
            {"stage": "f3_clip_records", "speed_m_s": args.speed,
             "capture_dir": str(args.capture_dir),
             "reading": "주 판독 = dev 적합 해독기를 로봇 캡처에 적용 (D162). ⑦은 "
                        "해독기가 없어 보정 임계 판독이고 행의 `reading`에 적혀 있다",
             "decoders": str(args.decoders),
             "n_rows": len(clip_records), "rows": clip_records,
             "note": "[확실] 대리 분포(D164 클립 묶음 표집)의 재료. 성분을 따로 요약하지 "
                     "않고 **클립 단위로** 남긴다 - 성분 간 상관을 보존하려면 그래야 한다"},
            indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        print(f"[alarm-timing] 클립 기록 {len(clip_records)}줄 -> {args.dump_clips}")
    print(f"[alarm-timing] -> {args.out}  ({payload['runtime_s'] / 60:.1f}분)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
