"""단계 2-③ 2부: 기록한 프레임에 **실제 감지기**를 돌려 경보 시점을 잰다 (D105의 필수 측정).

감지기 넷 (D115: GF 단독은 `[탐색]`이 아니라 여섯 번째 비교 입력이다):
- `circuit_gf`      : 커넥톰 회로의 **GF(DNp01) 단독** 판독 (비교 ⑥)
- `circuit_pattern` : 같은 회로의 **DN 전체 합산** 판독 (비교 ②, 해독기 없는 보수적 판독)
- `circuit_shuffled`: 연결을 섞은 회로의 DN 합산 판독 (구조 통제)
- `engineered`      : 공학식 (`lplc2_functional` 신호)

각 감지기의 임계값은 **공 없는 클립에서 헛경보율을 고정**해 잡는다(E0의 고정-FA 방식,
FA ≤ 0.20). 그 작동점에서 공 클립의 **경보 시각 → 접촉까지 남는 시간**을 잰다.
남는 시간이 **0.43 s**(새 제어기의 횡방향 회피 시간, D84)를 넘어야 쓸모가 있다.

해독기(D92)는 여기서 쓰지 않는다 - 이 판독은 **임계 판독**이고 그 점을 보고한다.
해독기 적합은 `scripts/f3_fit_decoder.py`(D117)에서 따로 한다.

공정성 점검(D116): 작동점 하나만 보고하지 않고 **임계값을 쓸어** 감지기마다
"헛경보율 대 0.43 s 이상 비율" 곡선을 내고, 모든 감지기를 **같은 헛경보 기준**
(0.00 · 0.05 · 0.10 · 0.20)에서 맞대 본다. 늦는 이유(연속 프레임 확정 비용·최초
검출 시점·경보 시 각크기)도 같이 잰다.

그래프 버전은 파일럿 설정이 정한다 (D114: 기본값은 DN 그래프 v0.3.0).

    python scripts/f3_detect.py --speeds 10,7,5
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CAPTURE_DIR = PROJECT_ROOT / "data" / "derived" / "f3_capture"
#: 필요 시간: 새 제어기가 횡방향 0.248 m를 비우는 시간 (D84 실측)
NEEDED_S = 0.43
#: 감지기마다의 경보 확정 프레임 수. 기본은 2이고 **공학식만 1**이다 - D126에서
#: 공학식에만 조정 기회를 주고(사후 조정, 경위는 `docs/f3_dn_graph.md` 8절) 같은 조정
#: 예산 안에서 고른 값이다. 회로 쪽은 건드리지 않았다.
MIN_FRAMES_DEFAULT = 2
MIN_FRAMES_BY_DETECTOR = {"engineered": 1}


def min_frames_for(detector: str) -> int:
    """그 감지기의 확정 프레임 수 (D126의 채택값)."""
    return int(MIN_FRAMES_BY_DETECTOR.get(detector, MIN_FRAMES_DEFAULT))
#: 헛경보 상한 (E0의 고정-FA 작동점 중 하나, D30)
FA_CEILING = 0.20
#: ⑦ 후보의 입력 반포화 상수 - E0에서 고른 값 (`f3_alarm_timing`과 같은 값, D163)
TTC_INTEGRATOR_HALF_SATURATION = 64.0


def load_manifest(speed: float, capture_dir=None) -> dict:
    path = Path(capture_dir or CAPTURE_DIR) / f"manifest_{speed:.0f}ms.json"
    return json.loads(path.read_text(encoding="utf-8"))


def encode_clip(frames, camera, settings, clip_id: str = "unknown"):
    """캡처 클립 부호화. **클립 이름을 보고서에 싣는다** - ⑦은 그 이름으로 Poisson
    열을 뽑으므로 이름이 빠지면 모든 클립이 같은 실현을 쓴다 (D321)."""
    from src.encoder.features import encode_frames

    return encode_frames(frames, camera=camera, settings=settings, clip_id=clip_id)


def circuit_spike_series(ctx, report, edges, clip_id: str, neuron_ids, fps: float):
    """회로를 돌려 **뉴런별 발화 시각**을 돌려준다 (경보 시각을 재려면 시계열이 필요하다)."""
    import numpy as np
    from brian2 import ms

    import src.circuit.adapted as ad
    import src.encoder.input_mapping as im

    rows = ctx.neurons[["neuron_id", "cell_type", "side"]].to_dict("records")
    plan = im.build_rate_plan(report, rows, ctx.pilot["mapping"])
    trains = im.rates_to_spike_trains(plan, clip_id=clip_id, seed=int(ctx.pilot["seed"]),
                                      fps=fps)
    driven = [nid for nid in plan.neuron_ids if len(trains[nid])]
    sim = ad.network_from_graph(
        ctx.neurons, edges, dt=float(ctx.pilot["dt_ms"]) * ms,
        drives=[ad.SpikeTrainDrive(driven, [trains[n] for n in driven])] if driven else [],
        interventions=None, rng_seed=int(ctx.pilot["seed"]))
    duration_ms = 1000.0 * report.n_frames / fps
    sim.run(duration_ms * ms)
    return {nid: np.asarray(sim.spike_times_ms(nid), dtype=float) for nid in neuron_ids}


def window_signal(spike_times_ms, n_frames: int, fps: float, window_ms: float) -> list[float]:
    """프레임마다 **최근 window_ms 안의 발화 수** (E0의 창 판독과 같은 형태)."""
    import numpy as np

    times = np.concatenate(list(spike_times_ms.values())) if spike_times_ms else np.array([])
    out = []
    for i in range(n_frames):
        t_ms = 1000.0 * (i + 1) / fps
        out.append(float(np.sum((times > t_ms - window_ms) & (times <= t_ms))))
    return out


def hemisphere_counts(spikes_ms, sides, n_frames: int, fps: float,
                      window_ms: float) -> list[tuple[float, float]]:
    """프레임마다 (좌 반구 발화 수, 우 반구 발화 수). 방향 판독에 쓴다 (D63: 입력은 동측)."""
    import numpy as np

    left = np.concatenate([v for k, v in spikes_ms.items() if sides.get(k) == "left"]
                          or [np.array([])])
    right = np.concatenate([v for k, v in spikes_ms.items() if sides.get(k) == "right"]
                           or [np.array([])])
    out = []
    for i in range(n_frames):
        t = 1000.0 * (i + 1) / fps
        out.append((float(np.sum((left > t - window_ms) & (left <= t))),
                    float(np.sum((right > t - window_ms) & (right <= t)))))
    return out


#: 영상 방위는 **+ = 화면 오른쪽**이고 캡처의 `bearing_deg`는 **+ = 왼쪽**이다.
#: 근거 `[확실]`: 10 m/s 캡처 54편에서 51편이 서로 반대 부호였고 상관은 −0.921이다
#: (dev 합성 클립에서는 오라클 방위와 인코더 방위가 60편 중 56편 같은 부호). 방향
#: 정답률을 bearing 기준으로 재므로 판독을 그 틀로 옮긴다 (D119).
AZIMUTH_TO_BEARING_SIGN = -1.0


def bearing_side_from_azimuth(azimuth_rad: float) -> float:
    """영상 방위 → bearing 틀의 부호 (+1 왼쪽 / −1 오른쪽 / 0 모름)."""
    if azimuth_rad is None or not (azimuth_rad == azimuth_rad):      # nan
        return 0.0
    if azimuth_rad == 0.0:
        return 0.0
    return AZIMUTH_TO_BEARING_SIGN * (1.0 if azimuth_rad > 0 else -1.0)


def engineered_direction(report) -> list[float]:
    """공학식 방향 판독: 검출된 덩어리의 방위를 bearing 틀의 부호로 옮긴 값."""
    out = []
    for f in report.features:
        if not f.detected:
            out.append(0.0)
        else:
            out.append(bearing_side_from_azimuth(f.azimuth_rad))
    return out


def engineered_signal(report) -> list[float]:
    """공학식 신호: 면적 팽창률 기반 (`lplc2_functional`과 같은 양)."""
    import numpy as np

    from src.baselines import lplc2_functional as lf

    series = lf.signal(report, alpha=0.5)
    key = "lplc2" if "lplc2" in series else list(series)[0]
    return [float(v) if np.isfinite(v) else 0.0 for v in series[key]]


def first_crossing(signal, threshold: float, min_frames: int = 2) -> int | None:
    """연속 `min_frames` 동안 임계를 넘는 첫 프레임 (E0의 트리거 규칙과 같다)."""
    run = 0
    for i, value in enumerate(signal):
        if value >= threshold:
            run += 1
            if run >= min_frames:
                return i
        else:
            run = 0
    return None


def per_cell_window_max(spike_times_ms, neuron_ids, n_frames: int, fps: float,
                        window_ms: float, until_frame: int | None = None) -> list[float]:
    """뉴런마다 **창 안 발화 수의 최댓값** 하나 (해독기 입력, D117).

    `window_signal`은 전 세포를 합치므로 "DN 집단 패턴"을 표현할 수 없다.
    여기서는 세포 하나를 특징 하나로 두고, 순서는 `neuron_ids` 순서를 따른다.

    `until_frame`을 주면 **그 프레임까지만** 본다 = **인과 누적 최댓값**(D167).
    주지 않으면 클립 전체를 본다 - 그 값은 경보 뒤 프레임까지 쓰므로 **인과적이지
    않다**. 폐루프는 인과 값만 쓸 수 있어서 두 정의를 구분해 둔다.
    """
    import numpy as np

    last = int(n_frames - 1 if until_frame is None else min(int(until_frame),
                                                            n_frames - 1))
    out = []
    for nid in neuron_ids:
        times = np.asarray(spike_times_ms.get(nid, []), dtype=float)
        best = 0.0
        for i in range(last + 1):
            t_ms = 1000.0 * (i + 1) / fps
            best = max(best, float(np.sum((times > t_ms - window_ms) & (times <= t_ms))))
        out.append(best)
    return out


def confirmation_cost_frames(signal, threshold: float, min_frames: int = 2) -> int | None:
    """첫 번째로 임계를 넘은 프레임과 **확정된 경보 프레임** 사이의 간격.

    경보 규칙이 연속 `min_frames`를 요구하므로 최솟값은 `min_frames - 1`이고,
    신호가 들쭉날쭉하면 그보다 커진다. "왜 늦었나"를 재는 양이다 (D116).
    """
    crossing = first_crossing(signal, threshold, min_frames)
    if crossing is None:
        return None
    first_rise = next(i for i, v in enumerate(signal) if v >= threshold)
    return int(crossing - first_rise)


def sweep_operating_points(null_signals, ball_signals, arrivals, *, fps: float,
                           needed_s: float, min_frames: int = 2) -> list[dict]:
    """임계값을 쓸어 (헛경보율, 경보율, 남는 시간이 충분한 비율)을 낸다 (D116).

    후보 임계값은 관측된 신호값 전부와 최댓값 바로 위 한 점이다. 임계값이
    오르면 헛경보율·경보율은 내려가기만 한다(단조).
    """
    import numpy as np

    values = sorted({float(v) for sig in list(null_signals) + list(ball_signals)
                     for v in sig})
    candidates = (values or [0.0]) + [max(values or [0.0]) + EPSILON]
    points = []
    for threshold in candidates:
        fa = sum(1 for sig in null_signals
                 if first_crossing(sig, threshold, min_frames) is not None)
        alarms, useful, remaining = 0, 0, []
        for sig, arrival in zip(ball_signals, arrivals):
            frame = first_crossing(sig, threshold, min_frames)
            if frame is None:
                continue
            alarms += 1
            left = (arrival - frame) / fps
            remaining.append(left)
            if left >= needed_s:
                useful += 1
        n_null = max(1, len(list(null_signals)))
        n_ball = max(1, len(list(ball_signals)))
        points.append({
            "threshold": float(threshold),
            "fa_rate": round(fa / n_null, 4),
            "alarm_rate": round(alarms / n_ball, 4),
            "fraction_ge_needed": round(useful / n_ball, 4),
            "remaining_median_s": (round(float(np.median(remaining)), 4)
                                   if remaining else None),
        })
    return points


#: 등록된 감지기 다섯 (④⑥②③⑦). **이 밖의 이름은 거부한다** (D290·D293): 예전에는
#: 모르는 이름이 `else` 가지로 떨어져 **DN 전체 회로(= ②)로 조용히 계산**됐고, 그래서
#: ⑦ ttc_integrator가 ②의 복사본으로 찍혔다.
DETECTOR_NAMES = ("engineered", "circuit_gf", "circuit_pattern", "circuit_shuffled",
                  "ttc_integrator")


def check_detector_names(names):
    """모르는 이름이 있으면 **무엇이 있는지 적어** 멈춘다 (D293)."""
    unknown = [n for n in names if n not in DETECTOR_NAMES]
    if unknown:
        raise SystemExit(
            f"모르는 감지기 이름: {unknown} - 실행을 거부한다 (D293). "
            f"등록된 이름은 {list(DETECTOR_NAMES)}다. 예전 코드는 모르는 이름을 "
            f"circuit_pattern으로 조용히 계산했다(D290)")
    return list(names)


def at_false_alarm(points, ceiling: float) -> dict | None:
    """같은 헛경보 기준에서 비교할 작동점: 상한을 지키는 **가장 낮은** 임계값.

    `calibrate`와 같은 선택이며, 없으면 None (그 상한에 도달할 수 없다).
    """
    under = [p for p in points if p["fa_rate"] <= ceiling]
    return min(under, key=lambda p: p["threshold"]) if under else None


#: 임계값을 무공 최대값보다 이만큼 올린다 (헛경보 0을 보장하는 최소 여유)
EPSILON = 1e-6


def calibrate(null_signals, ceiling: float = FA_CEILING, min_frames: int = 2) -> float:
    """공 없는 클립에서 헛경보율이 `ceiling` 이하가 되는 **가장 낮은** 임계값.

    무공 신호가 전부 같거나 0이면 **최대값 바로 위**를 쓴다. 예전 구현은 그때
    "최대값 + 1"로 떨어져 느린 공에서 공학식 경보율이 0.000이 됐다(측정 결함).
    """
    values = sorted({float(v) for sig in null_signals for v in sig})
    if not values:
        return EPSILON
    for threshold in values:
        fa = sum(1 for sig in null_signals
                 if first_crossing(sig, threshold, min_frames) is not None)
        if fa / max(1, len(null_signals)) <= ceiling:
            return float(threshold)
    return float(values[-1]) + EPSILON


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    import numpy as np

    parser = argparse.ArgumentParser(description="기록 프레임에 감지기 돌리기")
    parser.add_argument("--speeds", default="10,7,5")
    parser.add_argument("--detectors", default="engineered,circuit_gf,circuit_pattern,"
                                               "circuit_shuffled")
    parser.add_argument("--max_clips", type=int, default=None, help="감지기당 클립 수 상한")
    parser.add_argument("--window_ms", type=float, default=80.0)
    parser.add_argument("--capture-dir", dest="capture_dir",
                        default=str(CAPTURE_DIR),
                        help="캡처 폴더 (D121 재촬영은 다른 폴더에 있다)")
    parser.add_argument("--pilot-config", dest="pilot_config",
                        default=str(PROJECT_ROOT / "configs" / "F3_connectome.yaml"),
                        help="연결체 그래프를 정하는 파일럿 설정 (D114)")
    parser.add_argument("--fa-levels", dest="fa_levels", default="0.0,0.05,0.10,0.20",
                        help="같은 헛경보 기준에서 맞대 볼 수준 (D116)")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_detect.json"))
    args = parser.parse_args(argv)

    from src.encoder import features as fe
    from src.encoder.features import DEFAULT_SETTINGS, CameraIntrinsics
    from src.eval.compare import load_context

    ctx = load_context("dev", pilot_config=args.pilot_config)   # dev만 (규칙 11)
    fa_levels = [float(x) for x in args.fa_levels.split(",") if x]
    print(f"그래프 {ctx.graph_version}: 뉴런 {len(ctx.neurons)} · 간선 {len(ctx.edges)}",
          flush=True)
    settings = dict(DEFAULT_SETTINGS)
    settings.update(fe.CLOSED_LOOP_SETTINGS)        # 인코더 v3 (D109)
    detectors = check_detector_names([d for d in args.detectors.split(",") if d])
    speeds = [float(x) for x in args.speeds.split(",")]

    # 회로 변형: 원본과 섞은 것
    from src.connectome import shuffle as shuf

    # 출력 뉴런은 추출 때 붙은 role로 고른다 (이름 접두사로 고르면 그래프 버전마다
    # 달라진다). GF 단독은 DNp01 (비교 ⑥, D115).
    dn_ids = [str(x) for x in ctx.neurons.loc[ctx.neurons["role"] == "output",
                                              "neuron_id"]]
    gf_ids = [str(x) for x in ctx.neurons.loc[
        (ctx.neurons["role"] == "output") & (ctx.neurons["cell_type"] == "DNp01"),
        "neuron_id"]]
    if not dn_ids or not gf_ids:
        raise SystemExit("그래프에 출력 뉴런(role=output)이나 DNp01이 없다")
    # 섞은 회로(③)는 **이 그래프에서** 같은 규칙으로 다시 만든다 (D114)
    edges_shuffled, shuffle_report = shuf.shuffle_edges(ctx.edges,
                                                        seed=int(ctx.pilot["seed"]))
    # ⑦(D163)는 GF 입력 간선 예산을 그대로 베낀 적분기다
    gf_in_edges = ctx.edges[ctx.edges["post_id"].astype(str).isin(gf_ids)]

    rows, sweeps, started = [], [], time.monotonic()
    print(f"섞은 회로: 간선 변경 {shuffle_report.edges_changed_fraction:.3f} "
          f"({shuffle_report.edges_changed}/{shuffle_report.n_edges}), "
          f"차수 보존 {shuffle_report.degree_preserved}", flush=True)
    print(f"DN {len(dn_ids)}세포 (GF {len(gf_ids)})", flush=True)
    for speed in speeds:
        manifest = load_manifest(speed, args.capture_dir)
        fps = float(manifest["fps"])
        camera = CameraIntrinsics(width=160, height=fe.CLOSED_LOOP_ROWS, fx=120.0,
                                  fy=120.0, cx=79.5, cy=59.5, fps=fps)
        clips = manifest["clips"]
        if args.max_clips:
            null = [c for c in clips if not c["has_ball"]][:args.max_clips]
            ball = [c for c in clips if c["has_ball"]][:args.max_clips]
            clips = null + ball
        print(f"[{speed:.0f} m/s] 클립 {len(clips)}개 인코딩", flush=True)
        reports = {}
        for clip in clips:
            frames = fe.crop_for_closed_loop(np.load(PROJECT_ROOT / clip["path"]))
            reports[clip["clip_id"]] = encode_clip(frames, camera, settings,
                                                   clip_id=clip["clip_id"])

        for detector in detectors:
            signals, directions = {}, {}
            sides = {str(r["neuron_id"]): str(r["side"]) for r in
                     ctx.neurons[["neuron_id", "side"]].to_dict("records")}
            for clip in clips:
                cid = clip["clip_id"]
                report = reports[cid]
                if detector == "engineered":
                    signals[cid] = engineered_signal(report)
                    directions[cid] = engineered_direction(report)
                elif detector == "ttc_integrator":
                    # ⑦ (D163): 입력 1줄(1/TTC)을 세포 전부가 같이 보고 LIF 하나로
                    # 모인다. `f3_fit_alarm`·`f3_alarm_timing`과 **같은 경로**다.
                    # 방향은 ④와 같은 덩어리 방위 판독을 쓴다 (D163).
                    from src.baselines import ttc_integrator as ti

                    times = ti.spike_times_ms(
                        report, {"half_saturation": TTC_INTEGRATOR_HALF_SATURATION},
                        seed=int(ctx.pilot["seed"]), edges=gf_in_edges)
                    signals[cid] = window_signal({ti.OUTPUT_ID: times},
                                                 report.n_frames, fps, args.window_ms)
                    directions[cid] = engineered_direction(report)
                else:
                    ids = gf_ids if detector == "circuit_gf" else dn_ids
                    edges = (edges_shuffled if detector == "circuit_shuffled"
                             and edges_shuffled is not None else ctx.edges)
                    spikes = circuit_spike_series(ctx, report, edges, cid, ids, fps)
                    signals[cid] = window_signal(spikes, report.n_frames, fps,
                                                 args.window_ms)
                    hemis = hemisphere_counts(spikes, sides, report.n_frames, fps,
                                              args.window_ms)
                    # 왼쪽 반구가 더 켜지면 **왼쪽에서 오는 공**이다 (D63: 100 % 동측)
                    directions[cid] = [0.0 if l == r else (1.0 if l > r else -1.0)
                                       for l, r in hemis]
            null_sigs = [signals[c["clip_id"]] for c in clips if not c["has_ball"]]
            min_frames = min_frames_for(detector)      # D126: 공학식만 1
            threshold = calibrate(null_sigs, min_frames=min_frames)
            ball_clips = [c for c in clips if c["has_ball"]]
            ball_sigs = [signals[c["clip_id"]] for c in ball_clips]
            arrivals = [c["pre_steps"] + c["flight_steps"] for c in ball_clips]
            # 공 클립: 경보 프레임 → 접촉까지 남는 시간
            remaining, alarms, by_state = [], 0, {}
            confirm_costs, size_at_alarm, detect_lag = [], [], []
            n_ball = correct = judged = both = 0
            correct_off = judged_off = both_off = 0
            for clip in clips:
                state = clip["movement_state"]
                bucket = by_state.setdefault(state, {"n_null": 0, "fa": 0})
                if not clip["has_ball"]:
                    bucket["n_null"] += 1
                    if first_crossing(signals[clip["clip_id"]], threshold,
                                      min_frames) is not None:
                        bucket["fa"] += 1
                    continue
                n_ball += 1
                frame = first_crossing(signals[clip["clip_id"]], threshold,
                                       min_frames)
                if frame is None:
                    continue
                alarms += 1
                # 창 안에서 접촉(도착)은 pre_steps + flight_steps 프레임이다
                arrival = clip["pre_steps"] + clip["flight_steps"]
                left = (arrival - frame) / fps
                remaining.append(left)
                # 왜 늦었나 (D116): 확정 비용 · 최초 검출 대비 지연 · 경보 시 각크기
                cost = confirmation_cost_frames(signals[clip["clip_id"]], threshold,
                                                min_frames)
                if cost is not None:
                    confirm_costs.append(cost)
                feats = reports[clip["clip_id"]].features
                first_seen = next((f.frame for f in feats if f.detected), None)
                if first_seen is not None:
                    detect_lag.append(frame - int(first_seen))
                if frame < len(feats):
                    # 경보 프레임에 덩어리가 없으면 각크기는 nan이다 (그 자체가 정보:
                    # 회로는 검출이 끊긴 프레임에도 경보를 유지한다) - 세어서 적는다.
                    size_at_alarm.append(float(np.degrees(feats[frame].angular_size_rad)))
                # 방향 정답률을 **두 기준**으로 잰다 (D110):
                #   (a) 방위 부호 - 감지기가 화면에서 읽는 양
                #   (b) 조준 오프셋 부호 - 회피에 실제로 필요한 "맞을 쪽"
                bearing = float(clip["bearing_deg"])
                offset = float(clip.get("aim_dy", 0.0))
                guess = directions[clip["clip_id"]][frame]
                if abs(bearing) >= 5.0:
                    truth = 1.0 if bearing > 0 else -1.0
                    judged += 1
                    if guess == truth:
                        correct += 1
                        if left >= NEEDED_S:
                            both += 1
                if abs(offset) >= 0.01:
                    truth_o = 1.0 if offset > 0 else -1.0
                    judged_off += 1
                    if guess == truth_o:
                        correct_off += 1
                        if left >= NEEDED_S:
                            both_off += 1
            useful = [r for r in remaining if r >= NEEDED_S]
            row = {"speed_m_s": speed, "detector": detector, "threshold": threshold,
                   "min_frames": min_frames,
                   "n_ball": n_ball, "n_alarm": alarms,
                   "alarm_rate": round(alarms / max(1, n_ball), 4),
                   "miss_rate": round(1 - alarms / max(1, n_ball), 4),
                   "remaining_s": {
                       "median": round(float(np.median(remaining)), 4) if remaining else None,
                       "p25": round(float(np.percentile(remaining, 25)), 4) if remaining else None,
                       "p75": round(float(np.percentile(remaining, 75)), 4) if remaining else None,
                       "max": round(float(max(remaining)), 4) if remaining else None},
                   "fraction_remaining_ge_0p43": round(len(useful) / max(1, n_ball), 4),
                   "direction_by_bearing": {
                       "judged": judged, "correct": correct,
                       "accuracy": round(correct / max(1, judged), 4)},
                   "direction_by_hit_side": {
                       "judged": judged_off, "correct": correct_off,
                       "accuracy": round(correct_off / max(1, judged_off), 4)},
                   "joint_bearing": round(both / max(1, judged), 4),
                   "joint_hit_side": round(both_off / max(1, judged_off), 4),
                   "false_alarm_by_movement": {k: {"n": v["n_null"], "fa": v["fa"],
                                                   "rate": round(v["fa"] / max(1, v["n_null"]), 4)}
                                               for k, v in by_state.items()},
                   # D116: 늦는 이유를 재는 세 양
                   "lateness": {
                       "confirm_cost_frames_median": (round(float(np.median(confirm_costs)), 2)
                                                      if confirm_costs else None),
                       "frames_after_first_detection_median": (
                           round(float(np.median(detect_lag)), 2) if detect_lag else None),
                       "angular_size_at_alarm_deg_median": (
                           round(float(np.nanmedian(size_at_alarm)), 3)
                           if size_at_alarm and not np.all(np.isnan(size_at_alarm)) else None),
                       "n_alarms_without_size": int(np.sum(np.isnan(size_at_alarm)))
                       if size_at_alarm else 0,
                       "note": "확정 비용은 경보 규칙이 요구하는 연속 프레임(최소 1프레임), "
                               "검출 지연은 인코더가 처음 물체를 본 프레임부터 경보까지"}}
            rows.append(row)
            # D116: 같은 헛경보 기준에서 맞대 보는 곡선
            points = sweep_operating_points(null_sigs, ball_sigs, arrivals, fps=fps,
                                            needed_s=NEEDED_S,
                                            min_frames=min_frames)
            matched = {}
            for level in fa_levels:
                point = at_false_alarm(points, level)
                matched[f"{level:.2f}"] = point
            sweeps.append({"speed_m_s": speed, "detector": detector,
                           "n_points": len(points), "curve": points,
                           "at_false_alarm": matched})
            print("    같은 FA에서: " + " | ".join(
                f"FA≤{lvl} 경보 {pt['alarm_rate']:.3f} 유효 {pt['fraction_ge_needed']:.3f}"
                for lvl, pt in matched.items() if pt), flush=True)
            print(f"  {detector:>18s}: 경보율 {row['alarm_rate']:.3f} "
                  f"남는 시간 중앙 {row['remaining_s']['median']} s "
                  f"0.43 s 초과 {row['fraction_remaining_ge_0p43']:.3f} "
                  f"방향(방위) {row['direction_by_bearing']['accuracy']:.3f} "
                  f"방향(맞을쪽) {row['direction_by_hit_side']['accuracy']:.3f} "
                  f"결합 {row['joint_bearing']:.3f}/{row['joint_hit_side']:.3f} "
                  f"| 헛경보 " + " ".join(f"{k} {v['rate']:.2f}" for k, v in
                                        row["false_alarm_by_movement"].items()), flush=True)

    payload = {"stage": "f3_detect", "rows": rows, "needed_s": NEEDED_S,
               "fa_ceiling": FA_CEILING, "window_ms": args.window_ms,
               "split": "dev", "runtime_s": time.monotonic() - started,
               "graph_version": ctx.graph_version,
               "graph_hash": ctx.pilot["graph_hash"],
               "pilot_config": str(args.pilot_config),
        "capture_dir": str(args.capture_dir),
               "n_output_neurons": len(dn_ids), "n_gf_neurons": len(gf_ids),
               "shuffle_report": shuffle_report.as_dict(),
               "shuffle_reaches_output": shuf.check_reaches_output(
                   edges_shuffled, [str(x) for x in ctx.edges["pre_id"].unique()],
                   dn_ids),
               "fa_levels": fa_levels, "sweeps": sweeps,
               "min_frames_by_detector": {d: min_frames_for(d) for d in detectors},
               "note": "해독기(D92) 없는 **임계 판독**이다. rows의 임계값은 공 없는 "
                       "클립에서 헛경보율 <= 0.20이 되도록 잡았고, sweeps는 같은 "
                       "헛경보 기준에서 감지기를 맞대 보는 곡선이다 (D116)"}
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    print(f"[detect] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
