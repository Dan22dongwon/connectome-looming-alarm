"""놓친 공 검출을 조건별로 분해한다 (지시: 0.680의 나머지 32 %가 무엇인가).

각 프레임을 네 갈래로 가른다.
- `out_of_frame`  : 공이 **원본 프레임(120행)** 밖이다 (카메라가 못 본다)
- `cropped_away`  : 프레임 안이지만 **상단 55행 밖**이다 (자르기 때문에 잃는다, D109)
- `missed`        : 자른 입력 안에 있는데 인코더가 못 잡았다
- `detected`      : 잡았다

속도·방위·조준 오프셋·공의 화면 높이별로 비율을 낸다.

    python scripts/f3_detection_breakdown.py --speeds 10,7,5
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CAPTURE_DIR = PROJECT_ROOT / "data" / "derived" / "f3_capture"


def in_flight(index: int, pre_steps: int, flight_steps: int) -> bool:
    """발사부터 도착까지의 프레임인가 (그 밖은 공이 화면에 없는 당연한 경우다)."""
    return int(pre_steps) <= int(index) <= int(pre_steps) + int(flight_steps)


def classify(frame_ok: bool, in_crop: bool, detected: bool) -> str:
    if not frame_ok:
        return "out_of_frame"
    if not in_crop:
        return "cropped_away"
    return "detected" if detected else "missed"


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    import numpy as np

    parser = argparse.ArgumentParser(description="공 검출 실패 분해")
    parser.add_argument("--speeds", default="10,7,5")
    parser.add_argument("--max_clips", type=int, default=40)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports"
                                             / "f3_detection_breakdown.json"))
    args = parser.parse_args(argv)

    from src.encoder import features as fe

    rows, by_bucket = [], defaultdict(lambda: defaultdict(int))
    for speed in [float(x) for x in args.speeds.split(",")]:
        manifest = json.loads((CAPTURE_DIR / f"manifest_{speed:.0f}ms.json")
                              .read_text(encoding="utf-8"))
        fps = float(manifest["fps"])
        cam_full = fe.CameraIntrinsics(width=160, height=120, fx=120.0, fy=120.0,
                                       cx=79.5, cy=59.5, fps=fps)
        cam_crop = fe.CameraIntrinsics(width=160, height=fe.CLOSED_LOOP_ROWS, fx=120.0,
                                       fy=120.0, cx=79.5, cy=59.5, fps=fps)
        settings = dict(fe.DEFAULT_SETTINGS)
        settings.update(fe.CLOSED_LOOP_SETTINGS)
        clips = [c for c in manifest["clips"] if c["has_ball"]][:args.max_clips]
        counts = defaultdict(int)
        for clip in clips:
            frames = np.load(PROJECT_ROOT / clip["path"])
            rep = fe.encode_frames(fe.crop_for_closed_loop(frames), camera=cam_crop,
                                   settings=settings)
            pixels = clip.get("ball_pixels") or []
            bearing = abs(float(clip["bearing_deg"]))
            offset = abs(float(clip.get("aim_dy", 0.0)))
            pre = int(clip["pre_steps"]); fl = int(clip["flight_steps"])
            for i, feature in enumerate(rep.features):
                if i >= len(pixels):
                    break
                if not in_flight(i, pre, fl):
                    counts["outside_flight"] += 1      # 발사 전·통과 후
                    continue
                u, v, z = pixels[i]
                frame_ok = bool(z > 0 and 0 <= u < 160 and 0 <= v < 120)
                in_crop = bool(frame_ok and v < fe.CLOSED_LOOP_ROWS)
                bucket = classify(frame_ok, in_crop, feature.detected)
                counts[bucket] += 1
                by_bucket[("speed", f"{speed:.0f} m/s")][bucket] += 1
                band = ("0~10°" if bearing < 10 else "10~20°" if bearing < 20 else "20°+")
                by_bucket[("bearing", band)][bucket] += 1
                oband = ("0.10~0.13" if offset < 0.13 else
                         "0.13~0.17" if offset < 0.17 else "0.17~0.20")
                by_bucket[("aim_offset_m", oband)][bucket] += 1
                vband = ("상단 0~20" if v < 20 else "20~40" if v < 40 else
                         "40~55" if v < fe.CLOSED_LOOP_ROWS else
                         "55~80(자름)" if v < 80 else "80~120(자름)")
                by_bucket[("ball_row_v", vband)][bucket] += 1
        flight_total = (sum(counts.values()) - counts.get("outside_flight", 0)) or 1
        total = flight_total
        rows.append({"speed_m_s": speed, "n_clips": len(clips),
                     "n_flight_frames": flight_total,
                     "n_outside_flight": counts.get("outside_flight", 0),
                     **{k: counts.get(k, 0) for k in ("detected", "missed",
                                                      "cropped_away", "out_of_frame")},
                     "detected_rate": round(counts.get("detected", 0) / total, 4),
                     "cropped_rate": round(counts.get("cropped_away", 0) / total, 4),
                     "out_of_frame_rate": round(counts.get("out_of_frame", 0) / total, 4),
                     "missed_rate": round(counts.get("missed", 0) / total, 4)})
        print(f"{speed:>4.0f} m/s ({len(clips)}클립, 비행 {total}프레임, "
              f"비행 밖 {counts.get('outside_flight', 0)}): 잡음 "
              f"{rows[-1]['detected_rate']:.3f} | 자르기로 잃음 "
              f"{rows[-1]['cropped_rate']:.3f} | 프레임 밖 "
              f"{rows[-1]['out_of_frame_rate']:.3f} | 안에 있는데 놓침 "
              f"{rows[-1]['missed_rate']:.3f}", flush=True)

    grouped = {}
    for (dim, band), counts in by_bucket.items():
        total = sum(counts.values()) or 1
        grouped.setdefault(dim, {})[band] = {
            **{k: counts.get(k, 0) for k in ("detected", "missed", "cropped_away",
                                             "out_of_frame")},
            "n": total,
            "detected_rate": round(counts.get("detected", 0) / total, 4),
            "cropped_rate": round(counts.get("cropped_away", 0) / total, 4),
        }
    payload = {"stage": "f3_detection_breakdown", "crop_rows": fe.CLOSED_LOOP_ROWS,
               "settings": fe.CLOSED_LOOP_SETTINGS, "by_speed": rows,
               "by_dimension": grouped,
               "note": "cropped_away는 상단 55행 자르기(D109) 때문에 잃는 프레임이다"}
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    for dim, bands in grouped.items():
        print(f"\n[{dim}]")
        for band, v in sorted(bands.items()):
            print(f"  {band:>14s}: 잡음 {v['detected_rate']:.3f} 자르기 "
                  f"{v['cropped_rate']:.3f} (n={v['n']})")
    print(f"\n[breakdown] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
