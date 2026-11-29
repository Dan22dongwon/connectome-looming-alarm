"""⑦ 오프라인(클립 이름으로 시드) 대 온라인(환경·에피소드로 시드) 무공 발화 비교 [탐색] (D321).

두 경로는 **시드 규칙이 달라** 같은 실현을 낼 수 없다. 그래서 일치는 **비율**로 본다:
무공 클립 N편에서 "창(80 ms) 안 발화가 한 번이라도 1 이상"인 비율이 두 경로에서 이항
잡음 안에서 같은가. 고치기 전 오프라인은 모든 클립이 `"unknown"` 하나의 실현을 써서
이 비율이 0 또는 1뿐이었다.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main(argv=None) -> int:
    import argparse

    import numpy as np

    from scripts.f3_detect import window_signal
    from scripts.f3_detector_worker import build_signal
    from src.baselines import ttc_integrator as ti
    from src.encoder import features as fe
    from src.eval.compare import load_context

    parser = argparse.ArgumentParser(description="⑦ 시드 점검 [탐색]")
    parser.add_argument("--capture-dir", default="data/derived/f3_capture_v5c_d7p4")
    parser.add_argument("--n", type=int, default=48)
    parser.add_argument("--out", default="reports/f3_ttc_seed_check.json")
    args = parser.parse_args(argv)

    ctx = load_context("dev", pilot_config=str(PROJECT_ROOT / "configs" / "F3_connectome.yaml"))
    gf = [str(x) for x in ctx.neurons.loc[(ctx.neurons["role"] == "output")
                                          & (ctx.neurons["cell_type"] == "DNp01"), "neuron_id"]]
    gf_in = ctx.edges[ctx.edges["post_id"].astype(str).isin(gf)]
    camera = fe.CameraIntrinsics(width=160, height=fe.CLOSED_LOOP_ROWS, fx=120.0, fy=120.0,
                                 cx=79.5, cy=59.5, fps=50.0)
    settings = dict(fe.DEFAULT_SETTINGS)
    settings.update(fe.CLOSED_LOOP_SETTINGS)
    manifest = json.loads((PROJECT_ROOT / args.capture_dir / "manifest_10ms.json")
                          .read_text(encoding="utf-8"))
    nulls = [c for c in manifest["clips"] if not c["has_ball"]][:args.n]

    def offline(clip_id):
        rows = []
        for c in nulls:
            frames = fe.crop_for_closed_loop(np.load(PROJECT_ROOT / c["path"]))
            rep = fe.encode_frames(frames, camera=camera, settings=settings,
                                   clip_id=clip_id or c["clip_id"])
            times = ti.spike_times_ms(rep, {"half_saturation": 64.0},
                                      seed=int(ctx.pilot["seed"]), edges=gf_in)
            win = window_signal({ti.OUTPUT_ID: times}, rep.n_frames, 50.0, 80.0)
            rows.append(int(max(win) >= 1))
        return rows

    fixed = offline(None)                     # 고친 뒤: 클립마다 이름
    broken = offline("unknown")               # 고치기 전: 모두 같은 이름

    setup = {"detector": "ttc_integrator", "n_envs": 1, "rows": fe.CLOSED_LOOP_ROWS,
             "cols": 160, "fps": 50.0, "seed": 20271101,
             "timing": "reports/f3_alarm_timing_v5c_pooled_fa010.json",
             "pilot_config": str(PROJECT_ROOT / "configs" / "F3_connectome.yaml"),
             "alarm_decoders": "reports/f3_alarm_decoders.json",
             "decoders": "reports/f3_decoders.json"}
    signal, holder, _ = build_signal(setup)
    online = []
    for k, c in enumerate(nulls):
        frames = fe.crop_for_closed_loop(np.load(PROJECT_ROOT / c["path"]))
        signal.reset_envs([0], episode=k)       # 폐루프처럼 에피소드마다 시드가 바뀐다
        peak = 0.0
        for frame in frames:
            holder["frames"] = frame[None]
            values, _, _ = signal.detector_values()
            peak = max(peak, float(np.asarray(values).sum()))
        online.append(int(peak >= 1))

    def share(v):
        p = sum(v) / len(v)
        return round(p, 4), round(math.sqrt(p * (1 - p) / len(v)), 4)

    out = {"stage": "f3_ttc_seed_check", "mark": "[탐색]", "n_null": len(nulls),
           "offline_fixed": share(fixed), "offline_unknown_id": share(broken),
           "online": share(online),
           "note": "[확실] 비율 = 무공 클립에서 창 발화가 한 번이라도 1 이상인 비율 (평균, 표준오차). "
                   "시드 규칙이 달라 실현은 다르고 비율로만 맞댄다"}
    p1, s1 = out["offline_fixed"]
    p2, s2 = out["online"]
    out["z_fixed_vs_online"] = round((p1 - p2) / math.sqrt(s1 ** 2 + s2 ** 2), 3) if (s1 or s2) else None
    (PROJECT_ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
