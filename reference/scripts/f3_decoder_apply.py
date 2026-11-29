"""사전 등록한 해독기(D92·D117)를 **로봇 캡처 클립**에 적용해 방향 판독을 다시 잰다.

왜 따로 재는가: `scripts/f3_fit_decoder.py`는 사전 등록대로 **dev 합성 클립**에서
적합하고, `scripts/f3_detect.py`의 방향 숫자는 **고정 규칙**("더 켜진 반구" / "덩어리
방위 부호")으로 로봇 캡처에서 잰 값이다. 두 숫자를 나란히 놓으면 비교가 안 된다
(자료도 판독도 다르다). 여기서는 **적합한 해독기를 그대로 캡처에 적용**해서
같은 자료·같은 판독으로 네 입력을 맞댄다.

- 해독기는 다시 적합하지 않는다. `reports/f3_decoders.json`의 가중치를 읽어 쓴다.
- 특징은 적합 때와 **같은 방식**이다: 회로는 세포별 창 발화 수의 최댓값,
  공학식은 검출 프레임의 평균 방위(도).
- 라벨은 캡처의 `bearing_deg` 부호이고 정면 띠(|방위| < 5°)는 제외한다 (D112).
- 구간은 군집 부트스트랩(군집 = 에피소드)으로 붙인다.
- **test 분할은 열지 않는다.**

    python scripts/f3_decoder_apply.py --speeds 10
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CAPTURE_DIR = PROJECT_ROOT / "data" / "derived" / "f3_capture"
FRONTAL_DEG = 5.0


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    import numpy as np

    parser = argparse.ArgumentParser(description="해독기를 캡처 클립에 적용 (D117)")
    parser.add_argument("--speeds", default="10")
    parser.add_argument("--window_ms", type=float, default=80.0)
    parser.add_argument("--capture-dir", dest="capture_dir",
                        default=str(CAPTURE_DIR),
                        help="캡처 폴더 (D121 재촬영은 다른 폴더에 있다)")
    parser.add_argument("--decoders", default=str(PROJECT_ROOT / "reports" / "f3_decoders.json"))
    parser.add_argument("--pilot-config", dest="pilot_config",
                        default=str(PROJECT_ROOT / "configs" / "F3_connectome.yaml"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_decoder_applied.json"))
    args = parser.parse_args(argv)

    from src.connectome import shuffle as shuf
    from src.encoder import features as fe
    from src.encoder.features import DEFAULT_SETTINGS, CameraIntrinsics
    from src.eval import decoder as dec
    from src.eval.compare import load_context
    from scripts.f3_detect import circuit_spike_series, per_cell_window_max

    bundle = json.loads(Path(args.decoders).read_text(encoding="utf-8"))
    models = bundle["models"]
    ctx = load_context("dev", pilot_config=args.pilot_config)
    if bundle.get("graph_version") != ctx.graph_version:
        raise SystemExit(f"해독기는 {bundle.get('graph_version')} 그래프에서 적합됐는데 "
                         f"지금 그래프는 {ctx.graph_version}이다")
    settings = dict(DEFAULT_SETTINGS)
    settings.update(fe.CLOSED_LOOP_SETTINGS)        # 인코더 v3 (D109)

    dn_ids = [str(x) for x in ctx.neurons.loc[ctx.neurons["role"] == "output", "neuron_id"]]
    gf_ids = [str(x) for x in ctx.neurons.loc[
        (ctx.neurons["role"] == "output") & (ctx.neurons["cell_type"] == "DNp01"),
        "neuron_id"]]
    edges_shuffled, _ = shuf.shuffle_edges(ctx.edges, seed=int(ctx.pilot["seed"]))

    rows, started = [], time.monotonic()
    for speed in [float(x) for x in args.speeds.split(",") if x]:
        manifest = json.loads(
            (Path(args.capture_dir) / f"manifest_{speed:.0f}ms.json")
            .read_text(encoding="utf-8"))
        fps = float(manifest["fps"])
        camera = CameraIntrinsics(width=160, height=fe.CLOSED_LOOP_ROWS, fx=120.0,
                                  fy=120.0, cx=79.5, cy=59.5, fps=fps)
        clips = [c for c in manifest["clips"]
                 if c["has_ball"] and abs(float(c["bearing_deg"])) >= FRONTAL_DEG]
        print(f"[{speed:.0f} m/s] 공 클립 {len(clips)}편 (정면 띠 제외)", flush=True)
        reports = {c["clip_id"]: fe.encode_frames(
            fe.crop_for_closed_loop(np.load(PROJECT_ROOT / c["path"])),
            camera=camera, settings=settings, clip_id=c["clip_id"]) for c in clips}

        for detector, model in models.items():
            ids = gf_ids if detector == "circuit_gf" else dn_ids
            X, y, groups = [], [], []
            for clip in clips:
                report = reports[clip["clip_id"]]
                if detector == "engineered":
                    az = [f.azimuth_rad for f in report.features if f.detected]
                    if not az:
                        continue
                    X.append([float(np.degrees(np.nanmean(az)))])
                else:
                    edges = edges_shuffled if detector == "circuit_shuffled" else ctx.edges
                    spikes = circuit_spike_series(ctx, report, edges, clip["clip_id"],
                                                  ids, fps)
                    X.append(per_cell_window_max(spikes, ids, report.n_frames, fps,
                                                 args.window_ms))
                # 해독기는 dev에서 **영상 방위 틀**(+ = 화면 오른쪽)의 라벨로
                # 적합됐고 캡처의 bearing_deg는 부호가 반대다 (D119: 54편 중 51편
                # 반대, 상관 −0.921). 라벨을 같은 틀로 옮겨 채점한다.
                y.append(1.0 if float(clip["bearing_deg"]) < 0 else 0.0)
                groups.append(f"{clip['movement_state']}_{clip['clip_id'].split('_ep')[-1]}")
            if not X:
                continue
            if len(model["mean"]) != len(X[0]):
                raise SystemExit(f"{detector}: 해독기 입력 {len(model['mean'])}차원 vs "
                                 f"특징 {len(X[0])}차원")
            predicted = dec.predict(model, X)
            correct = [float(p == t) for p, t in zip(predicted, y)]
            lo, hi = dec.cluster_bootstrap_ci(correct, groups, seed=int(ctx.pilot["seed"]))
            row = {"speed_m_s": speed, "detector": detector,
                   "n_clips": len(y), "n_left": int(sum(y)),
                   "majority_rate": round(max(sum(y), len(y) - sum(y)) / len(y), 4),
                   "accuracy": round(float(np.mean(correct)), 4), "ci95": [lo, hi],
                   "fit_accuracy_on_dev": model["fit_accuracy"],
                   "cv_accuracy_on_dev": model["cross_validation"]["accuracy"],
                   "n_features": model["n_features"]}
            rows.append(row)
            print(f"  {detector:>18s}: 방위 정확도 {row['accuracy']:.3f} {row['ci95']} "
                  f"(다수 규칙 {row['majority_rate']:.3f}, n={row['n_clips']}) "
                  f"| dev 교차검증 {row['cv_accuracy_on_dev']}", flush=True)

    payload = {"stage": "f3_decoder_applied", "rows": rows,
               "graph_version": ctx.graph_version,
               "decoders": str(args.decoders),
               "capture_dir": str(args.capture_dir),
               "frontal_excluded_deg": FRONTAL_DEG, "window_ms": args.window_ms,
               "runtime_s": time.monotonic() - started,
               "label_frame": "영상 방위 틀 (+ = 화면 오른쪽). bearing_deg와 부호가 "
                              "반대이므로 라벨을 그 틀로 옮겨 채점했다 (D119)",
               "note": "[확실] 해독기를 **다시 적합하지 않고** dev에서 적합한 가중치를 "
                       "로봇 캡처에 적용했다. 즉 자료 전이(합성 → 로봇) 성능이다. "
                       "캡처는 방위와 맞을 쪽을 독립으로 뽑은 클립이므로(D111 이전) "
                       "여기 숫자는 **방위** 판독만 말한다"}
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                              encoding="utf-8")
    print(f"[apply] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
