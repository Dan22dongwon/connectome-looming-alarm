"""D118: 클립당 회로 계산 비용을 **그래프 버전마다** 재측정하고 폐루프 평가 시간을 갱신한다.

D90의 "프레임당 5.2 ms"는 DN이 둘뿐인 v0.2.0 그래프에서 잰 값이다. v0.3.0은
세포 345개·간선 1,160개이므로 그 숫자를 그대로 쓸 수 없다.

재는 것 (로봇 머리 카메라 캡처 프레임, 인코더 v3):
- 인코딩 시간 / 클립
- 회로 시뮬레이션 시간 / 클립, 프레임당 ms
- 위 값으로 환산한 **에피소드 하나**(160 정책 스텝)의 감지기 비용
- 사전 등록한 폐루프 평가(감지기 3종 × 시드 5 × 9조건 × 128에피소드)의 벽시계 추정

**측정값만 적는다.** 학습 비용(D102의 18시간)은 여기서 재지 않는다.

    python scripts/f3_circuit_cost.py --clips 5
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CAPTURE_DIR = PROJECT_ROOT / "data" / "derived" / "f3_capture"
#: 폐루프 평가 규모 (D93 + D115의 ⑥ 승격). 회로를 돌리는 입력은 ②③⑥ 세 종이다.
EPISODE_STEPS = 160
CIRCUIT_INPUTS = 3
SEEDS = 5
CONDITIONS = 9
EPISODES = 128


def main(argv=None) -> int:
    import argparse

    import numpy as np

    parser = argparse.ArgumentParser(description="회로 계산 비용 재측정 (D118)")
    parser.add_argument("--clips", type=int, default=5, help="버전마다 돌릴 클립 수")
    parser.add_argument("--speed", type=float, default=10.0)
    parser.add_argument("--window_ms", type=float, default=80.0)
    parser.add_argument("--configs", default="F3_connectome.yaml,E0_connectome_pilot.yaml")
    parser.add_argument("--ttc-integrator", dest="ttc_integrator", action="store_true",
                        help="⑦ 후보(단순 적분 대조, E0 최고 AUC)의 비용도 같은 "
                             "클립으로 잰다 - 제안서의 비용 칸 근거 (D159)")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_circuit_cost.json"))
    args = parser.parse_args(argv)

    from src.encoder import features as fe
    from src.encoder.features import DEFAULT_SETTINGS, CameraIntrinsics
    from src.eval.compare import load_context
    from scripts.f3_detect import circuit_spike_series

    manifest = json.loads(
        (CAPTURE_DIR / f"manifest_{args.speed:.0f}ms.json").read_text(encoding="utf-8"))
    fps = float(manifest["fps"])
    camera = CameraIntrinsics(width=160, height=fe.CLOSED_LOOP_ROWS, fx=120.0, fy=120.0,
                              cx=79.5, cy=59.5, fps=fps)
    settings = dict(DEFAULT_SETTINGS)
    settings.update(fe.CLOSED_LOOP_SETTINGS)        # 인코더 v3 (D109)
    clips = [c for c in manifest["clips"] if c["has_ball"]][:args.clips]
    frames_by_clip = {c["clip_id"]: fe.crop_for_closed_loop(
        np.load(PROJECT_ROOT / c["path"])) for c in clips}

    rows = []
    for name in [c for c in args.configs.split(",") if c]:
        ctx = load_context("dev", pilot_config=PROJECT_ROOT / "configs" / name)
        dn_ids = [str(x) for x in ctx.neurons.loc[ctx.neurons["role"] == "output",
                                                  "neuron_id"]]
        encode_s, circuit_s, n_frames = [], [], []
        for clip in clips:
            frames = frames_by_clip[clip["clip_id"]]
            t0 = time.monotonic()
            report = fe.encode_frames(frames, camera=camera, settings=settings)
            t1 = time.monotonic()
            circuit_spike_series(ctx, report, ctx.edges, clip["clip_id"], dn_ids, fps)
            t2 = time.monotonic()
            encode_s.append(t1 - t0)
            circuit_s.append(t2 - t1)
            n_frames.append(report.n_frames)
        per_frame_ms = 1000.0 * float(np.mean(circuit_s)) / float(np.mean(n_frames))
        episode_s = per_frame_ms * EPISODE_STEPS / 1000.0
        eval_s = episode_s * CIRCUIT_INPUTS * SEEDS * CONDITIONS * EPISODES
        row = {
            "pilot_config": name,
            "graph_version": ctx.graph_version,
            "n_neurons": int(len(ctx.neurons)),
            "n_edges": int(len(ctx.edges)),
            "n_output_neurons": len(dn_ids),
            "n_clips": len(clips),
            "frames_per_clip": int(np.mean(n_frames)),
            "encode_s_per_clip": round(float(np.mean(encode_s)), 4),
            "circuit_s_per_clip": round(float(np.mean(circuit_s)), 4),
            "circuit_s_per_clip_sd": round(float(np.std(circuit_s)), 4),
            "circuit_ms_per_frame": round(per_frame_ms, 3),
            "episode_s": round(episode_s, 3),
            "closed_loop_eval_hours": round(eval_s / 3600.0, 2),
        }
        rows.append(row)
        print(f"[{ctx.graph_version}] 뉴런 {row['n_neurons']} · 간선 {row['n_edges']} "
              f"| 회로 {row['circuit_s_per_clip']:.3f} s/클립 "
              f"= {row['circuit_ms_per_frame']:.2f} ms/프레임 "
              f"| 에피소드 {row['episode_s']:.2f} s "
              f"| 평가 {row['closed_loop_eval_hours']:.2f} 시간", flush=True)

    if args.ttc_integrator:
        # ⑦ 후보: 입력 세포가 전부 **같은 1/TTC**를 보고 LIF 하나로 모인다. 그래프는
        # 지금 그래프의 GF 입력 간선 예산을 그대로 베낀다 (구조만 없앤 대조).
        from src.baselines import ttc_integrator as ti

        ctx = load_context("dev",
                           pilot_config=PROJECT_ROOT / "configs" / "F3_connectome.yaml")
        gf_ids = [str(x) for x in ctx.neurons.loc[
            (ctx.neurons["role"] == "output") & (ctx.neurons["cell_type"] == "DNp01"),
            "neuron_id"]]
        gf_in_edges = ctx.edges[ctx.edges["post_id"].astype(str).isin(gf_ids)]
        encode_s, circuit_s, n_frames = [], [], []
        for clip in clips:
            frames = frames_by_clip[clip["clip_id"]]
            t0 = time.monotonic()
            report = fe.encode_frames(frames, camera=camera, settings=settings)
            t1 = time.monotonic()
            ti.spike_times_ms(report, {"half_saturation": 64.0},
                              seed=int(ctx.pilot["seed"]), edges=gf_in_edges)
            t2 = time.monotonic()
            encode_s.append(t1 - t0)
            circuit_s.append(t2 - t1)
            n_frames.append(report.n_frames)
        per_frame_ms = 1000.0 * float(np.mean(circuit_s)) / float(np.mean(n_frames))
        rows.append({
            "pilot_config": "F3_connectome.yaml (ttc_integrator = ⑦ 후보)",
            "graph_version": f"{ctx.graph_version} + ttc_integrator",
            "n_neurons": int(len(gf_in_edges)) + 1,
            "n_edges": int(len(gf_in_edges)),
            "n_output_neurons": 1,
            "n_clips": len(clips),
            "frames_per_clip": int(np.mean(n_frames)),
            "encode_s_per_clip": round(float(np.mean(encode_s)), 4),
            "circuit_s_per_clip": round(float(np.mean(circuit_s)), 4),
            "circuit_s_per_clip_sd": round(float(np.std(circuit_s)), 4),
            "circuit_ms_per_frame": round(per_frame_ms, 3),
            "episode_s": round(per_frame_ms * EPISODE_STEPS / 1000.0, 3),
            "closed_loop_eval_hours": round(
                per_frame_ms * EPISODE_STEPS / 1000.0 * SEEDS * CONDITIONS
                * EPISODES / 3600.0, 2),
            "note": "입력 1줄(1/TTC) · 세포마다 같은 신호 · 반포화 64.0(E0 선택값). "
                    "평가 시간은 **입력 1종** 기준이다",
        })
        print(f"[⑦ 후보] 간선 {rows[-1]['n_edges']} | 적분기 "
              f"{rows[-1]['circuit_ms_per_frame']:.2f} ms/프레임 "
              f"| 입력 1종 평가 {rows[-1]['closed_loop_eval_hours']:.2f} 시간", flush=True)

    payload = {
        "stage": "f3_circuit_cost",
        "speed_m_s": args.speed,
        "rows": rows,
        "projection": {
            "episode_steps": EPISODE_STEPS,
            "circuit_inputs": CIRCUIT_INPUTS,
            "seeds": SEEDS,
            "conditions": CONDITIONS,
            "episodes_per_cell": EPISODES,
            "note": "환산은 **직렬 1환경 기준**이다 [추정]. 환경을 병렬로 돌려도 회로는 "
                    "브라이언2 단일 프로세스이므로 이 시간이 그대로 들어간다. "
                    "①(정답)·⑤(하한)은 감지기가 없고 ④(공학식)는 인코더 비용만 든다",
        },
        "note": "[확실] 실측값. 같은 클립·같은 인코더(v3)로 그래프 버전만 바꿔 쟀다",
    }
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                              encoding="utf-8")
    print(f"[cost] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
