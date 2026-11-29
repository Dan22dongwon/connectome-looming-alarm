"""캡처 클립을 **폐루프와 같은 온라인 경로**(`f3_detector_worker.build_signal`)에 재생한다 [탐색].

⑦은 캡처 실현 헛경보가 0.000인데 폐루프 무공 경보율이 0.32~0.53이다(D314). 같은 캡처
무공 클립을 온라인 경로에 넣어 경보가 나는지 본다:

- 온라인에서도 경보가 나면 → **오프라인·온라인 구현 차이**가 원인이다
- 온라인에서 안 나면 → 폐루프 고유의 무엇(로봇 움직임·렌더링 등)이 원인이다

④를 대조로 같이 돈다. 시뮬레이터는 쓰지 않는다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def replay(detector: str, clips, *, timing: str, alarm_decoders: str, decoders: str):
    import numpy as np

    from scripts.f3_detector_worker import build_signal
    from src.encoder import features as fe
    from src.eval import decoder as dec

    setup = {"detector": detector, "n_envs": 1, "rows": fe.CLOSED_LOOP_ROWS, "cols": 160,
             "fps": 50.0, "seed": 20271101, "timing": timing,
             "pilot_config": str(PROJECT_ROOT / "configs" / "F3_connectome.yaml"),
             "alarm_decoders": alarm_decoders, "decoders": decoders}
    signal, holder, report = build_signal(setup)
    rows = []
    for clip in clips:
        frames = fe.crop_for_closed_loop(np.load(PROJECT_ROOT / clip["path"]))
        signal.reset_envs([0], episode=0)
        scores, first = [], None
        run = 0
        for t, frame in enumerate(frames):
            holder["frames"] = frame[None]
            values, _, _ = signal.detector_values()
            if signal.alarm_model is not None:
                s = float(dec.predict_proba(signal.alarm_model, values.tolist())[0])
            else:
                s = float(np.asarray(values, dtype=float).sum(axis=1)[0])
            scores.append(s)
            if t < signal.warmup_steps:        # 예열 프레임은 경보를 걸지 않는다
                run = 0
                continue
            run = run + 1 if s >= signal.threshold else 0
            if first is None and run >= signal.min_frames:
                first = t
        rows.append({"clip_id": clip["clip_id"], "has_ball": clip["has_ball"],
                     "alarm_frame": first, "max_score": round(max(scores), 6),
                     "n_frames": len(frames)})
    return rows, {"threshold": signal.threshold, "min_frames": signal.min_frames,
                  "warmup_steps": signal.warmup_steps, "reading": report["calibration"]["reading"]}


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="온라인 경로 재생 [탐색]")
    parser.add_argument("--capture-dir", default="data/derived/f3_capture_v5c_d7p4")
    parser.add_argument("--detectors", default="ttc_integrator,engineered")
    parser.add_argument("--n", type=int, default=48, help="무공·공 클립 각각")
    parser.add_argument("--timing", default="reports/f3_alarm_timing_v5c_pooled_fa010.json")
    parser.add_argument("--alarm-decoders", default="reports/f3_alarm_decoders.json")
    parser.add_argument("--decoders", default="reports/f3_decoders.json")
    parser.add_argument("--clip-records", default="reports/f3_clip_records_v5c_pooled_fa010.json")
    parser.add_argument("--out", default="reports/f3_replay_online.json")
    args = parser.parse_args(argv)

    manifest = json.loads((PROJECT_ROOT / args.capture_dir / "manifest_10ms.json")
                          .read_text(encoding="utf-8"))
    nulls = [c for c in manifest["clips"] if not c["has_ball"]][:args.n]
    balls = [c for c in manifest["clips"] if c["has_ball"]][:args.n]
    # 오프라인 기록 (같은 클립): 합동 꼬리표 d7p4_ 를 붙여 찾는다
    offline = {}
    recs = json.loads((PROJECT_ROOT / args.clip_records).read_text(encoding="utf-8"))["rows"]
    for r in recs:
        offline[(r["detector"], r["clip_id"])] = r
    out = {"stage": "f3_replay_online", "mark": "[탐색]", "capture_dir": args.capture_dir,
           "detectors": {}}
    for det in [d for d in args.detectors.split(",") if d]:
        rows, cal = replay(det, nulls + balls, timing=args.timing,
                           alarm_decoders=args.alarm_decoders, decoders=args.decoders)
        for row in rows:
            off = offline.get((det, "d7p4_" + row["clip_id"]))
            row["offline_alarmed"] = None if off is None else bool(off["alarmed"])
        on_null = [r for r in rows if not r["has_ball"]]
        on_ball = [r for r in rows if r["has_ball"]]
        summary = {
            **cal,
            "online_null_alarm_rate": round(sum(r["alarm_frame"] is not None for r in on_null) / len(on_null), 4),
            "offline_null_alarm_rate": round(sum(bool(r["offline_alarmed"]) for r in on_null) / len(on_null), 4),
            "online_ball_alarm_rate": round(sum(r["alarm_frame"] is not None for r in on_ball) / len(on_ball), 4),
            "offline_ball_alarm_rate": round(sum(bool(r["offline_alarmed"]) for r in on_ball) / len(on_ball), 4),
            "null_max_score_median": sorted(r["max_score"] for r in on_null)[len(on_null) // 2],
            "n_null": len(on_null), "n_ball": len(on_ball)}
        out["detectors"][det] = {"summary": summary, "rows": rows}
        print(det, json.dumps(summary, ensure_ascii=False), flush=True)
    (PROJECT_ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    print("→", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
