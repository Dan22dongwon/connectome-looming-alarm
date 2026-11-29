"""D285 진단 `[탐색]`: **적합 자료의 화면 영역**이 해독기를 얼마나 바꾸는가 (D294).

해독기는 **dev 합성 클립 120행 전체**로 적합되고(공 행 중앙 59.5 = cy, 상단 55행 안
0.000) 폐루프는 **상단 55행**만 쓴다(D109). 같은 캡처에서 **로봇 캡처(상단 55행)로
적합한 해독기**와 **dev 적합 해독기**를 나란히 재서 그 비대칭의 몫을 본다.

자기 자료로 재지 않으려고 **환경으로 가른다** (D294): 적합은 `--fit-envs`,
평가는 `--eval-envs`이고 **두 해독기를 같은 평가 절반에서** 읽는다.

    python scripts/f3_decoder_asymmetry.py --capture-dir data/derived/f3_capture_v1c \
        --out reports/f3_decoder_asymmetry_v1c.json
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
FA_LEVELS = (0.0, 0.05, 0.10, 0.20)
FRONTAL_DEG = 5.0
#: 해독기 라벨 1 = `bearing_deg < 0` (`f3_alarm_timing`의 약속과 같다)
_ENV = re.compile(r"env(\d+)")


def env_of(clip_id: str) -> int:
    found = _ENV.search(clip_id)
    if not found:
        raise ValueError(f"클립 이름에 환경 번호가 없다: {clip_id}")
    return int(found.group(1))


def alarm_labels(clip: dict, n_frames: int) -> list[int]:
    """D129와 같은 라벨: 공 있는 클립은 **발사부터 접촉까지 1**, 무공은 전부 0."""
    if not clip.get("has_ball"):
        return [0] * n_frames
    start = int(clip["pre_steps"])
    end = min(n_frames, start + int(clip["flight_steps"]) + 1)
    return [1 if start <= i < end else 0 for i in range(n_frames)]


def direction_label(clip: dict) -> float | None:
    bearing = float(clip["bearing_deg"])
    if abs(bearing) < FRONTAL_DEG:
        return None
    return 1.0 if bearing < 0 else 0.0


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    import numpy as np

    parser = argparse.ArgumentParser(description="해독기 적합 자료 비대칭 진단 (D294)")
    parser.add_argument("--capture-dir", dest="capture_dir", required=True)
    parser.add_argument("--speed", type=float, default=10.0)
    parser.add_argument("--window_ms", type=float, default=80.0)
    parser.add_argument("--fit-envs", dest="fit_envs", default="0-15")
    parser.add_argument("--eval-envs", dest="eval_envs", default="16-31")
    parser.add_argument("--detectors", default=",".join(DETECTORS))
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--alarm-decoders", dest="alarm_decoders",
                        default=str(PROJECT_ROOT / "reports" / "f3_alarm_decoders.json"))
    parser.add_argument("--decoders",
                        default=str(PROJECT_ROOT / "reports" / "f3_decoders.json"))
    parser.add_argument("--pilot-config", dest="pilot_config",
                        default=str(PROJECT_ROOT / "configs" / "F3_connectome.yaml"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    from src.connectome import shuffle as shuf
    from src.encoder import features as fe
    from src.encoder.features import DEFAULT_SETTINGS, CameraIntrinsics
    from src.eval import decoder as dec
    from src.eval.compare import load_context
    from scripts.f3_alarm_timing import (TTC_INTEGRATOR_HALF_SATURATION, fa_level_rows,
                                         lead_summary)
    from scripts.f3_detect import (check_detector_names, circuit_spike_series,
                                   engineered_signal, first_crossing, min_frames_for,
                                   per_cell_window_max, window_signal)
    from scripts.f3_fit_alarm import per_frame_features

    def span(text: str) -> set[int]:
        lo, _, hi = text.partition("-")
        return set(range(int(lo), int(hi or lo) + 1))

    fit_envs, eval_envs = span(args.fit_envs), span(args.eval_envs)
    if fit_envs & eval_envs:
        raise SystemExit(f"적합·평가 환경이 겹친다: {sorted(fit_envs & eval_envs)}")
    detectors = check_detector_names([d for d in args.detectors.split(",") if d])

    ctx = load_context("dev", pilot_config=args.pilot_config)   # dev만 (규칙 11)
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
    clips = manifest["clips"]
    fps = float(manifest["fps"])
    # `f3_alarm_timing`과 **같은** 카메라 (상단 55행 크롭 기준, D109)
    camera = CameraIntrinsics(width=160, height=fe.CLOSED_LOOP_ROWS, fx=120.0,
                              fy=120.0, cx=79.5, cy=59.5, fps=fps)
    by_id = {c["clip_id"]: c for c in clips}
    reports = {c["clip_id"]: fe.encode_frames(
        fe.crop_for_closed_loop(np.load(PROJECT_ROOT / c["path"])),
        camera=camera, settings=settings, clip_id=c["clip_id"]) for c in clips}
    print(f"캡처 {len(clips)}편 · {fps:.0f} fps · 적합 환경 {len(fit_envs)}개 / "
          f"평가 환경 {len(eval_envs)}개", flush=True)

    groups = {cid: env_of(cid) for cid in by_id}
    fit_ids = [cid for cid in by_id if groups[cid] in fit_envs]
    eval_ids = [cid for cid in by_id if groups[cid] in eval_envs]
    eval_ball = [cid for cid in eval_ids if by_id[cid]["has_ball"]]
    eval_null = [cid for cid in eval_ids if not by_id[cid]["has_ball"]]
    arrivals = {cid: float(by_id[cid]["pre_steps"] + by_id[cid]["flight_steps"])
                for cid in eval_ball}
    ceilings = {cid: float(by_id[cid]["flight_steps"]) / fps for cid in eval_ball}

    dev_alarm = json.loads(Path(args.alarm_decoders).read_text(encoding="utf-8"))["models"]
    dev_dir = json.loads(Path(args.decoders).read_text(encoding="utf-8"))["models"]

    report: dict = {
        "stage": "f3_decoder_asymmetry", "registered": "D294", "mark": "[탐색]",
        "capture_dir": args.capture_dir, "fa_levels": list(FA_LEVELS),
        "fit_envs": sorted(fit_envs), "eval_envs": sorted(eval_envs),
        "n_fit_clips": len(fit_ids), "n_eval_ball": len(eval_ball),
        "n_eval_null": len(eval_null), "detectors": {},
        "note": "[탐색] 로봇 적합은 **보정 시드 20271101 캡처**의 적합 절반에서만 "
                "적합하고, 두 해독기를 **같은 평가 절반**에서 읽는다. 공 수가 절반이라 "
                "구간이 넓다 - 판정이 아니라 진단이다 (D294)",
    }
    started = time.monotonic()
    for detector in detectors:
        ids = gf_ids if detector == "circuit_gf" else dn_ids
        edges = edges_shuffled if detector == "circuit_shuffled" else ctx.edges
        spikes_by_clip, frame_rows, dir_rows = {}, {}, {}
        for cid in by_id:
            rep = reports[cid]
            if detector == "engineered":
                frame_rows[cid] = [[v] for v in engineered_signal(rep)]
                az = [f.azimuth_rad for f in rep.features if f.detected]
                dir_rows[cid] = ([float(np.degrees(np.nanmean(az)))] if az else None)
            elif detector == "ttc_integrator":
                from src.baselines import ttc_integrator as ti

                times = ti.spike_times_ms(
                    rep, {"half_saturation": TTC_INTEGRATOR_HALF_SATURATION},
                    seed=int(ctx.pilot["seed"]), edges=gf_in_edges)
                frame_rows[cid] = [[v] for v in window_signal(
                    {ti.OUTPUT_ID: times}, rep.n_frames, fps, args.window_ms)]
                az = [f.azimuth_rad for f in rep.features if f.detected]
                dir_rows[cid] = ([float(np.degrees(np.nanmean(az)))] if az else None)
            else:
                spikes = circuit_spike_series(ctx, rep, edges, cid, ids, fps)
                spikes_by_clip[cid] = spikes
                frame_rows[cid] = per_frame_features(spikes, ids, rep.n_frames, fps,
                                                     args.window_ms)
                dir_rows[cid] = per_cell_window_max(spikes, ids, rep.n_frames, fps,
                                                    args.window_ms)

        # ---- 로봇 캡처로 적합 (적합 절반만) ----
        X, y, g = [], [], []
        for cid in fit_ids:
            rows = frame_rows[cid]
            labels = alarm_labels(by_id[cid], reports[cid].n_frames)
            X.extend(rows); y.extend(labels[:len(rows)]); g.extend([groups[cid]] * len(rows))
        robot_alarm = None
        if len(set(y)) >= 2:
            robot_alarm = dec.fit_logistic(X, y, seed=args.seed)
            cv = dec.group_cv_report(X, y, g, k=args.folds, seed=args.seed)
            cv.pop("tested_indices", None); cv.pop("correct_flags", None)
            robot_alarm["cross_validation"] = cv
            robot_alarm["fit_accuracy"] = dec.accuracy(robot_alarm, X, y)
        Xd, yd, gd = [], [], []
        for cid in fit_ids:
            label = direction_label(by_id[cid])
            if label is None or dir_rows[cid] is None or not by_id[cid]["has_ball"]:
                continue
            Xd.append(dir_rows[cid]); yd.append(label); gd.append(groups[cid])
        robot_dir = None
        if len(set(yd)) >= 2:
            robot_dir = dec.fit_logistic(Xd, yd, seed=args.seed)
            cvd = dec.group_cv_report(Xd, yd, gd, k=args.folds, seed=args.seed)
            cvd.pop("tested_indices", None); cvd.pop("correct_flags", None)
            robot_dir["cross_validation"] = cvd

        # ---- 두 해독기를 같은 평가 절반에서 읽는다 ----
        out = {}
        min_frames = min_frames_for(detector)
        dir_key = "engineered" if detector == "ttc_integrator" else detector
        for name, alarm_model, dir_model in (("dev 적합", dev_alarm.get(detector),
                                              dev_dir.get(dir_key)),
                                             ("로봇 적합", robot_alarm, robot_dir)):
            if alarm_model is None:
                out[name] = {"reason": "해독기 없음"}
                continue
            series = {cid: [float(p) for p in dec.predict_proba(alarm_model,
                                                               frame_rows[cid])]
                      for cid in eval_ids}
            levels = fa_level_rows(series, eval_ball, eval_null, arrivals, ceilings,
                                   fps=fps, min_frames=min_frames, levels=FA_LEVELS)
            # 짝 구간(②−③)을 내려면 **클립별 지표**가 있어야 한다: 두 감지기가
            # **같은 45개 공**을 보므로 짝 비교가 맞다 (1차 폐루프와 달리 캡처는
            # 공 목록이 같다).
            for row in levels:
                flags = {}
                for cid in eval_ball:
                    frame = first_crossing(series[cid], row["threshold"], min_frames)
                    lead = None if frame is None else (arrivals[cid] - frame) / fps
                    flags[cid] = int(lead is not None and lead >= 0.43)
                row["ge_needed_by_clip"] = flags
                # **규칙 5**: 경보가 안 난 공도 분모에 남긴다. `lead_s.fraction_ge_needed`
                # 는 경보가 **난 공만** 분모로 쓰므로(`lead_summary`) 경보율이 다른
                # 감지기끼리 비교하면 어긋난다 - 두 값을 **둘 다** 적는다.
                row["ge_needed_over_all_balls"] = round(
                    sum(flags.values()) / len(flags), 4) if flags else None
            for row in levels:
                # 방향 정답률: 경보 프레임까지의 인과 특징으로 (D167)
                judged = correct = 0
                if dir_model is not None:
                    for cid in eval_ball:
                        bearing = float(by_id[cid]["bearing_deg"])
                        if abs(bearing) < FRONTAL_DEG:
                            continue
                        frame = first_crossing(series[cid], row["threshold"], min_frames)
                        if frame is None:
                            continue
                        if detector in ("engineered", "ttc_integrator"):
                            causal = [f.azimuth_rad for f in
                                      reports[cid].features[:frame + 1] if f.detected]
                            feature = ([float(np.degrees(np.nanmean(causal)))]
                                       if causal else None)
                        else:
                            feature = per_cell_window_max(
                                spikes_by_clip[cid], ids, reports[cid].n_frames, fps,
                                args.window_ms, until_frame=frame)
                        if feature is None:
                            continue
                        judged += 1
                        predicted = float(dec.predict(dir_model, [feature])[0])
                        side = -1.0 if predicted >= 0.5 else 1.0
                        correct += int((side < 0) == (bearing < 0))
                # 같은 해독기를 **클립 전체 특징**(인과 아님)으로도 읽는다: 인과
                # 자름(경보 프레임까지) 때문에 떨어지는 몫을 가르기 위한 것이다.
                judged_clip = correct_clip = 0
                if dir_model is not None:
                    for cid in eval_ball:
                        bearing = float(by_id[cid]["bearing_deg"])
                        if abs(bearing) < FRONTAL_DEG or dir_rows[cid] is None:
                            continue
                        judged_clip += 1
                        predicted = float(dec.predict(dir_model, [dir_rows[cid]])[0])
                        side = -1.0 if predicted >= 0.5 else 1.0
                        correct_clip += int((side < 0) == (bearing < 0))
                row["direction"] = {
                    "judged": judged, "correct": correct,
                    "accuracy": round(correct / judged, 4) if judged else None,
                    "judged_clip_max": judged_clip, "correct_clip_max": correct_clip,
                    "accuracy_clip_max": (round(correct_clip / judged_clip, 4)
                                          if judged_clip else None),
                    "note": "`accuracy`는 **경보 프레임까지**의 인과 특징(D167), "
                            "`accuracy_clip_max`는 클립 전체 특징이다"}
            out[name] = {"levels": levels,
                         "cross_validation": (alarm_model.get("cross_validation")
                                              if name == "로봇 적합" else
                                              alarm_model.get("cross_validation")),
                         "direction_cv": (robot_dir or {}).get("cross_validation")
                         if name == "로봇 적합" else (dir_model or {}).get("cross_validation")}
        report["detectors"][detector] = out
        print(f"  {detector:>18s} 끝 ({time.monotonic() - started:.0f} s)", flush=True)

    def paired_ci(flags_a: dict, flags_b: dict, *, iters: int = 10_000,
                  seed: int = 20271101):
        """같은 공을 짝으로 둔 부트스트랩 구간 (군집 = 클립). `[확실: 절차]`"""
        shared = sorted(set(flags_a) & set(flags_b))
        if not shared:
            return None, 0
        diffs = np.array([flags_a[c] - flags_b[c] for c in shared], dtype=float)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(diffs), size=(iters, len(diffs)))
        means = diffs[draws].mean(axis=1)
        return ([round(float(np.percentile(means, 2.5)), 4),
                 round(float(np.percentile(means, 97.5)), 4)], len(shared))

    # ---- ②−③를 판독별·기준점별로 ----
    pairs = {}
    for name in ("dev 적합", "로봇 적합"):
        for level in FA_LEVELS:
            try:
                a = next(r for r in report["detectors"]["circuit_pattern"][name]["levels"]
                         if abs(r["fa_level"] - level) < 1e-9)
                b = next(r for r in report["detectors"]["circuit_shuffled"][name]["levels"]
                         if abs(r["fa_level"] - level) < 1e-9)
            except (KeyError, StopIteration):
                continue
            # 짝 차이는 **모든 공**을 분모로 둔 값으로 낸다 (규칙 5) - 구간을 내는
            # 클립별 지표와 같은 분모여야 한다.
            pa = a["ge_needed_over_all_balls"]
            pb = b["ge_needed_over_all_balls"]
            gap = abs(a["false_alarm_rate"] - b["false_alarm_rate"])
            pairs[f"{name} FA<={level:.2f}"] = {
                "pattern_ge_needed": pa, "shuffled_ge_needed": pb,
                "denominator": "공 전체 (경보 없는 공도 분모, 규칙 5)",
                "pattern_ge_needed_alarmed_only": a["lead_s"]["fraction_ge_needed"],
                "shuffled_ge_needed_alarmed_only": b["lead_s"]["fraction_ge_needed"],
                "difference": round((pa or 0) - (pb or 0), 4),
                "false_alarm_pattern": a["false_alarm_rate"],
                "false_alarm_shuffled": b["false_alarm_rate"],
                "false_alarm_gap": round(gap, 4),
                **(lambda ci, n: {"ci95_paired_bootstrap": ci, "n_paired_balls": n,
                                  "ci_method": "짝 부트스트랩 10,000회 (군집 = 클립, "
                                               "같은 공을 두 감지기가 본다)"})(
                    *paired_ci(a.get("ge_needed_by_clip") or {},
                               b.get("ge_needed_by_clip") or {})),
                "mark": "[불확실] 실현 헛경보 차 > 0.03 (D292 (2))" if gap > 0.03 else "",
            }
    report["pattern_minus_shuffled"] = pairs
    for det in report["detectors"].values():          # 파일을 작게 둔다
        for got in det.values():
            for row in (got.get("levels") or []):
                row.pop("ge_needed_by_clip", None)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    for key, row in pairs.items():
        print(f"{key:22s} ②−③ {row['difference']:+.4f} "
              f"{row.get('ci95_paired_bootstrap')} (공 {row.get('n_paired_balls')}) "
              f"헛경보 차 {row['false_alarm_gap']} {row['mark']}")
    print(f"→ {args.out}  ({(time.monotonic() - started) / 60:.1f}분)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
