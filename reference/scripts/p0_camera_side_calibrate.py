"""P0-2: ⑧ **좌우 전용 기준선**의 해독기 적합과 임계값 보정 (2026-11-16 심사 지시).

묻는 것 `[확실]`: 커넥톰이 주는 이득이 "공이 **어느 쪽**이냐"는 정보 하나로
설명되는가. 그래서 ⑧은 커넥톰도 ④의 η 함수도 TTC도 쓰지 않는다.

- **경보 값** = 검출 덩어리의 **각크기(도)** 한 개. "뭔가 크게 보인다"가 전부다.
- **방향 특징** = 검출 프레임의 **평균 방위(도)** - ④가 쓰는 것과 **같은 특징**이다
  (`scripts/f3_fit_decoder.py:103~107`). 그래서 ⑥ − ⑧의 차이는 "커넥톰이냐 단순
  크기+쪽이냐" 하나로 좁혀진다.

**절차는 등록된 판독과 같은 것을 쓴다** `[확실]` - 같은 함수를 부른다:
`f3_gf_specificity`의 `fit_one`(로지스틱·군집 교차검증)·`capture_row`(헛경보 천장
아래 가장 낮은 임계 + 확정 프레임)·`direction_accuracy`, 라벨은 `f3_fit_alarm.frame_labels`,
방향 라벨은 `f3_fit_decoder.clip_azimuth_deg`의 부호(정면 띠 5° 제외).

회로를 돌리지 않으므로 **빠르다** - 발화 시뮬레이션이 없고 인코더만 돈다 `[확실]`.
결과는 등록된 판독 보고서와 **같은 꼴**(`readouts.<이름>.{alarm,direction,capture}`)
로 쓰므로 폐루프 실행기가 `--readout-report`로 그대로 읽는다.

**test 분할은 열지 않는다** (규칙 11).

    python scripts/p0_camera_side_calibrate.py \
        --capture-dir data/derived/f3_capture_v5c_pooled --speed 10 \
        --main-fa-ceiling 0.10 --out reports/p0/f3_readouts_camera_side.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.f3_fit_alarm import frame_labels                       # noqa: E402
from scripts.f3_fit_decoder import clip_azimuth_deg                 # noqa: E402
from scripts.f3_gf_specificity import (                             # noqa: E402
    FRONTAL_DEG, can_fit, capture_row, direction_accuracy, fit_one)
from src.eval import decoder as dec                                 # noqa: E402

NAME = "camera_side"
WINDOW_MS = 80.0


def alarm_rows(report) -> list[list[float]]:
    """프레임마다 [각크기(도)]. 검출되지 않은 프레임은 **0으로 둔다** - 폐루프가
    같은 값을 쓰기 때문이다(`f3_closed_loop.detector_values`)."""
    out = []
    for f in report.features:
        size = (float(np.degrees(f.angular_size_rad))
                if f.detected and np.isfinite(f.angular_size_rad) else 0.0)
        out.append([size])
    return out


def direction_row(report) -> list[float] | None:
    """클립 하나의 방향 특징 = 검출 프레임의 **평균 방위(도)** (④와 같다)."""
    az = [f.azimuth_rad for f in report.features if f.detected
          and np.isfinite(f.azimuth_rad)]
    if not az:
        return None
    return [float(np.degrees(np.nanmean(az)))]


def main(argv=None) -> int:
    import argparse

    from src.encoder import features as fe
    from src.encoder.features import CameraIntrinsics
    from src.eval.compare import encode_all, load_context

    parser = argparse.ArgumentParser(description="⑧ 좌우 전용 기준선 보정 (P0-2)")
    parser.add_argument("--capture-dir", dest="capture_dir",
                        default="data/derived/f3_capture_v5c_pooled")
    parser.add_argument("--speed", type=float, default=10.0)
    parser.add_argument("--main-fa-ceiling", dest="main_fa_ceiling", type=float,
                        default=0.10)
    parser.add_argument("--max-clips", dest="max_clips", type=int, default=None)
    parser.add_argument("--max-clips-direction", dest="max_clips_direction",
                        type=int, default=200)
    parser.add_argument("--max-capture-clips", dest="max_capture_clips", type=int,
                        default=None)
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--pilot-config", dest="pilot_config",
                        default="configs/F3_connectome.yaml")
    parser.add_argument("--out", default="reports/p0/f3_readouts_camera_side.json")
    args = parser.parse_args(argv)

    started = time.monotonic()
    #: 맥락은 **클립 목록과 오라클 라벨** 때문에 읽는다 - 회로는 쓰지 않는다 `[확실]`.
    ctx = load_context("dev", pilot_config=args.pilot_config)
    settings = dict(fe.DEFAULT_SETTINGS)
    settings.update(fe.CLOSED_LOOP_SETTINGS)
    fps = float(ctx.camera.fps)
    reports = encode_all(ctx)
    clip_ids = list(ctx.clip_ids)[:args.max_clips]
    n_approach = sum(1 for cid in clip_ids
                     if ctx.oracle[cid].get("collision_time_s") is not None)

    labelled = [(cid, clip_azimuth_deg(ctx.oracle[cid])) for cid in ctx.clip_ids]
    labelled = [(cid, az) for cid, az in labelled
                if np.isfinite(az) and abs(az) >= FRONTAL_DEG][:args.max_clips_direction]
    direction_label = {cid: (1.0 if az > 0 else 0.0) for cid, az in labelled}
    print(f"dev 클립 {len(clip_ids)}편 (접근 {n_approach}편) · 방향 적합 "
          f"{len(labelled)}편 · {fps:.0f} fps", flush=True)

    X, y, groups, dX, dy, dgroups = [], [], [], [], [], []
    for cid in clip_ids:
        report = reports[cid]
        rows = alarm_rows(report)
        X.extend(rows)
        y.extend(frame_labels(ctx.oracle[cid], report.n_frames, fps))
        groups.extend([ctx.group_of[cid]] * len(rows))
        if cid in direction_label:
            one = direction_row(report)
            if one is not None:
                dX.append(one)
                dy.append(direction_label[cid])
                dgroups.append(ctx.group_of[cid])

    ok, reason = can_fit(X, y)
    if not ok:
        raise SystemExit(f"경보 해독기를 적합할 수 없다 - {reason}")
    alarm = fit_one(X, y, groups, seed=args.seed, folds=args.folds)
    dok, dreason = can_fit(dX, dy)
    direction = (fit_one(dX, dy, dgroups, seed=args.seed, folds=args.folds)
                 if dok else None)
    print(f"  경보: 적합 {alarm['fit_accuracy']:.3f} · 교차검증 "
          f"{alarm['cross_validation']['accuracy']:.3f} "
          f"{alarm['cross_validation']['ci95']}", flush=True)
    print(f"  방향: " + (f"교차검증 {direction['cross_validation']['accuracy']:.3f}"
                        if direction else f"없음 ({dreason})"), flush=True)

    # ---- 캡처에서 같은 규칙으로 임계값 보정 ----
    manifest = json.loads((PROJECT_ROOT / args.capture_dir /
                           f"manifest_{args.speed:.0f}ms.json").read_text(encoding="utf-8"))
    cap_fps = float(manifest["fps"])
    camera = CameraIntrinsics(width=160, height=fe.CLOSED_LOOP_ROWS, fx=120.0, fy=120.0,
                              cx=79.5, cy=59.5, fps=cap_fps)
    clips = (manifest["clips"][:args.max_capture_clips] if args.max_capture_clips
             else manifest["clips"])
    by_id = {c["clip_id"]: c for c in clips}
    ball_ids = [c["clip_id"] for c in clips if c["has_ball"]]
    null_ids = [c["clip_id"] for c in clips if not c["has_ball"]]
    arrivals = {cid: float(by_id[cid]["pre_steps"] + by_id[cid]["flight_steps"])
                for cid in ball_ids}
    ceilings = {cid: float(by_id[cid]["flight_steps"]) / cap_fps for cid in ball_ids}
    bearings = {cid: float(by_id[cid]["bearing_deg"]) for cid in ball_ids}
    print(f"캡처 {args.speed:.0f} m/s {len(clips)}편 (공 {len(ball_ids)} / 무공 "
          f"{len(null_ids)}) · {cap_fps:.0f} fps", flush=True)

    probability, raw_size, dir_features = {}, {}, {}
    for index, clip in enumerate(clips):
        cid = clip["clip_id"]
        report = fe.encode_frames(
            fe.crop_for_closed_loop(np.load(PROJECT_ROOT / clip["path"])),
            camera=camera, settings=settings)
        rows = alarm_rows(report)
        probability[cid] = [float(p) for p in dec.predict_proba(alarm, rows)]
        #: ⑧이 **실제로 쓰는** 판독은 각크기 원값이다 (아래 `size_row` 참조).
        raw_size[cid] = [float(r[0]) for r in rows]
        one = direction_row(report)
        if one is not None:
            dir_features[cid] = one
        if (index + 1) % 200 == 0:
            print(f"  캡처 {index + 1}/{len(clips)}편 "
                  f"({(time.monotonic() - started) / 60:.1f}분)", flush=True)

    #: (ㄱ) 적합한 해독기 확률로 보정해 본다 - **기록으로 남긴다**(아래 결함 보고).
    logistic_row = capture_row(probability, ball_ids, null_ids, arrivals, ceilings,
                               fps=cap_fps, detector=NAME,
                               ceiling=args.main_fa_ceiling)
    #: (ㄴ) ⑧이 **쓰는** 판독: 각크기 **원값**에 같은 규칙으로 임계를 보정한다
    #: (헛경보 천장 아래 가장 낮은 임계 + 확정 프레임 2). 해독기를 쓰지 않으므로
    #: 폐루프는 `alarm_model=None` 경로로 돌고 점수가 곧 각크기(도)다 `[확실]`.
    row = capture_row(raw_size, ball_ids, null_ids, arrivals, ceilings,
                      fps=cap_fps, detector=NAME, ceiling=args.main_fa_ceiling)
    row["reading"] = "보정 임계 (각크기 도)"
    logistic_row["reading"] = "해독기 확률"
    cap_dir = direction_accuracy(direction, dir_features, bearings)
    print(f"  (ㄱ) 해독기 확률 판독: 임계 {logistic_row['threshold']} · 경보율 "
          f"{logistic_row['alarm_rate']} · 헛경보 {logistic_row['false_alarm_rate']}",
          flush=True)
    print(f"  {NAME} 캡처(쓰는 판독): 임계 {row['threshold']}도 · 경보율 "
          f"{row['alarm_rate']} · 선행 중앙 {row['lead_s']['median']} s · >=0.43 s "
          f"{row['lead_s']['fraction_ge_needed']} · 헛경보 {row['false_alarm_rate']} · "
          f"방향 {cap_dir['accuracy']}", flush=True)

    payload = {
        "stage": "p0_camera_side_calibrate", "registered": "P0-2 (2026-11-16 심사)",
        "split": "dev", "form": "logistic",
        "readouts": {NAME: {
            "spec": {"name": NAME, "graph": "none",
                     "label": "⑧ 좌우 전용 기준선 (각크기 경보 + 덩어리 방위)",
                     "question": "P0-2", "n_features": 1,
                     "alarm_feature": "angular_size_deg (보정 임계 판독)",
                     "direction_feature": "mean azimuth_deg (④와 같다)",
                     "uses_connectome": False},
            #: **경보 해독기를 쓰지 않는다** `[확실]`. dev에서 적합한 로지스틱은
            #: 각크기에 **음수** 가중치를 주어(아래 `alarm_logistic_rejected`)
            #: 캡처에서 경보가 한 번도 켜지지 않았다 - 크기만으로는 "다가온다"가
            #: 아니라 "크게 보인다"만 재기 때문이다(dev 음성에는 **지나가는** 큰
            #: 공이 들어 있다). 그래서 ⑧은 각크기 **원값**에 보정 임계를 쓴다.
            "alarm": None,
            "alarm_status": "쓰지 않는다 - 보정 임계 판독 (사유: 아래 기록)",
            "alarm_logistic_rejected": {
                "model": alarm, "capture": logistic_row,
                "why": "[확실: 실측] dev 적합 가중치가 음수(-0.1338)여서 각크기가 "
                       "클수록 경보 확률이 낮아진다. 캡처에서 경보율 0.0 - "
                       "작동점이 서지 않는다. 지우지 않고 결과로 남긴다"},
            "direction": direction,
            "direction_status": dreason or "적합",
            "capture": row, "capture_direction": cap_dir}},
        "window_ms": WINDOW_MS, "frontal_excluded_deg": FRONTAL_DEG,
        "n_dev_clips": len(clip_ids), "n_dev_approach_clips": n_approach,
        "n_direction_clips": len(labelled),
        "n_capture_ball": len(ball_ids), "n_capture_null": len(null_ids),
        "capture_dir": str(args.capture_dir), "capture_speed_m_s": args.speed,
        "seed": int(args.seed), "folds": int(args.folds),
        "runtime_s": time.monotonic() - started,
        "note": "[확실] 커넥톰을 쓰지 않는다. 경보는 각크기 한 개, 방향은 ④와 같은 "
                "덩어리 방위다. 적합·보정 절차와 함수는 등록된 판독과 같은 것을 "
                "썼다. test 분할은 열지 않았다",
    }
    out = PROJECT_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"이미 있다 - 덮지 않는다: {out}")
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {out}  ({(time.monotonic() - started) / 60:.1f}분)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
