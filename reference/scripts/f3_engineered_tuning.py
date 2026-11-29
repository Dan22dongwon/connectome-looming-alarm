"""D126: 공학식(④)에만 조정 기회를 준다 - 같은 조정 예산으로 쓸어 최선 설정을 쓴다.

**경위를 숨기지 않는다**: 이 조정은 **결과를 본 뒤** 시작했다. 10 m/s에서 공학식이
회로보다 늦는 이유가 "최초 검출 뒤 7프레임 대기"로 측정됐고(D116), 그 지연이 조정으로
줄어드는 것인지 감지기의 성질인지 가르기 위해 **상대에게 유리한 쪽으로** 조정한다.
회로 쪽 판독은 E0에서 이미 격자를 옮긴 전례가 있다(D24).

조정 대상은 공학식이 **언제 울리는가**를 정하는 두 값이다:

- `min_frames` - 경보 확정에 필요한 연속 프레임 수 (D126이 적은 1~7)
- `alpha` - `eta = max(dθ/dt, 0) · exp(−alpha · θ)`의 크기 억제 계수. 크면 각크기가
  작을 때 상대적으로 큰 신호가 나오므로 **일찍 울리는 쪽**으로 움직인다. 격자는 E0에서
  이 기준선에 쓴 값들이다(`src/baselines/lplc2_functional.CANDIDATES`).

임계값은 다른 감지기와 **같은 절차**로 공 없는 클립에서 보정한다(FA 상한 0.20). 선택
기준은 **FA ≤ 0.10에서 0.43 s 이상 비율**이고, 비기면 원 설정 → 작은 `min_frames` →
작은 `alpha` 순으로 고른다. 후보 수는 조정 예산 20개 이하다
(`src/baselines/common.TUNING_BUDGET`).

    python scripts/f3_engineered_tuning.py --speeds 10,7,5
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CAPTURE_DIR = PROJECT_ROOT / "data" / "derived" / "f3_capture"
#: 원 설정 (지금까지 보고한 ④)
ORIGINAL = {"alpha": 0.5, "min_frames": 2}
#: D126이 적은 범위: 확정 프레임 1~7 (alpha는 원 설정 고정)
PREREGISTERED = [{"alpha": 0.5, "min_frames": m} for m in range(1, 8)]
#: 남은 예산으로 더 넓게 (같은 예산 20개 안). alpha 격자는 E0의 이 기준선 격자다.
EXTRA = [{"alpha": a, "min_frames": m}
         for a in (1.5, 3.0, 6.0, 10.0) for m in (1, 2, 3)]
#: 선택에 쓰는 헛경보 수준 (관문 표와 같은 값)
SELECT_FA = 0.10
MAIN_SPEED = 10.0


def score_at(row: dict, fa: float = SELECT_FA) -> float:
    """선택 점수: 그 헛경보 상한에서의 `0.43 s 이상` 비율 (없으면 −1)."""
    point = (row.get("at_false_alarm") or {}).get(f"{fa:.2f}")
    return float(point["fraction_ge_needed"]) if point else -1.0


def choose_best(rows: list[dict], fa: float = SELECT_FA) -> dict:
    """최선 후보. 비기면 **원 설정 → 작은 min_frames → 작은 alpha** 순.

    조정이 이긴 것처럼 보이지 않게 하려고 비길 때 원 설정을 먼저 고른다.
    """
    if not rows:
        raise ValueError("후보가 없다")
    best = max(score_at(r, fa) for r in rows)
    tied = [r for r in rows if score_at(r, fa) == best]
    return sorted(tied, key=lambda r: (not r.get("is_original", False),
                                       r["min_frames"], r["alpha"]))[0]


def candidates() -> list[dict]:
    grid = PREREGISTERED + [c for c in EXTRA if c not in PREREGISTERED]
    from src.baselines.common import TUNING_BUDGET

    if len(grid) > TUNING_BUDGET:
        raise SystemExit(f"후보 {len(grid)}개 > 조정 예산 {TUNING_BUDGET}개")
    return grid


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    import numpy as np

    parser = argparse.ArgumentParser(description="공학식 조정 (D126)")
    parser.add_argument("--speeds", default="10,7,5")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_engineered_tuning.json"))
    args = parser.parse_args(argv)

    from src.baselines import lplc2_functional as lf
    from src.baselines.common import TUNING_BUDGET
    from src.encoder import features as fe
    from src.encoder.features import DEFAULT_SETTINGS, CameraIntrinsics
    from scripts.f3_detect import (NEEDED_S, at_false_alarm, calibrate,
                                   confirmation_cost_frames, first_crossing,
                                   sweep_operating_points)

    grid = candidates()
    print(f"후보 {len(grid)}개 (예산 {TUNING_BUDGET}) | 선택 기준 FA <= {SELECT_FA} 에서 "
          f"{NEEDED_S} s 이상 비율", flush=True)

    settings = dict(DEFAULT_SETTINGS)
    settings.update(fe.CLOSED_LOOP_SETTINGS)        # 인코더 v3 (D109)
    rows, started = [], time.monotonic()
    for speed in [float(x) for x in args.speeds.split(",") if x]:
        manifest = json.loads(
            (CAPTURE_DIR / f"manifest_{speed:.0f}ms.json").read_text(encoding="utf-8"))
        fps = float(manifest["fps"])
        camera = CameraIntrinsics(width=160, height=fe.CLOSED_LOOP_ROWS, fx=120.0,
                                  fy=120.0, cx=79.5, cy=59.5, fps=fps)
        clips = manifest["clips"]
        reports = {c["clip_id"]: fe.encode_frames(
            fe.crop_for_closed_loop(np.load(PROJECT_ROOT / c["path"])),
            camera=camera, settings=settings) for c in clips}
        nulls = [c for c in clips if not c["has_ball"]]
        balls = [c for c in clips if c["has_ball"]]
        arrivals = [c["pre_steps"] + c["flight_steps"] for c in balls]
        print(f"[{speed:.0f} m/s] 공 {len(balls)} · 무공 {len(nulls)}", flush=True)

        for cand in grid:
            eta = {cid: [float(v) if np.isfinite(v) else 0.0
                         for v in lf.signal(r, alpha=cand["alpha"])["eta"]]
                   for cid, r in reports.items()}
            min_frames = int(cand["min_frames"])
            null_sigs = [eta[c["clip_id"]] for c in nulls]
            ball_sigs = [eta[c["clip_id"]] for c in balls]
            threshold = calibrate(null_sigs, min_frames=min_frames)
            points = sweep_operating_points(null_sigs, ball_sigs, arrivals, fps=fps,
                                            needed_s=NEEDED_S, min_frames=min_frames)
            matched = {f"{lvl:.2f}": at_false_alarm(points, lvl)
                       for lvl in (0.0, 0.05, 0.10, 0.20)}
            # 보정된 작동점에서의 성질 (다른 감지기와 같은 보고 형태)
            alarms, useful, lags, sizes, costs = 0, 0, [], [], []
            for clip, sig in zip(balls, ball_sigs):
                frame = first_crossing(sig, threshold, min_frames)
                if frame is None:
                    continue
                alarms += 1
                arrival = clip["pre_steps"] + clip["flight_steps"]
                if (arrival - frame) / fps >= NEEDED_S:
                    useful += 1
                feats = reports[clip["clip_id"]].features
                first_seen = next((f.frame for f in feats if f.detected), None)
                if first_seen is not None:
                    lags.append(frame - int(first_seen))
                if frame < len(feats):
                    sizes.append(float(np.degrees(feats[frame].angular_size_rad)))
                cost = confirmation_cost_frames(sig, threshold, min_frames)
                if cost is not None:
                    costs.append(cost)
            rows.append({
                "speed_m_s": speed, "alpha": cand["alpha"], "min_frames": min_frames,
                "preregistered": cand in PREREGISTERED,
                "is_original": cand == ORIGINAL,
                "threshold": threshold,
                "alarm_rate": round(alarms / max(1, len(balls)), 4),
                "fraction_ge_needed": round(useful / max(1, len(balls)), 4),
                "at_false_alarm": {k: (None if v is None else
                                       {"alarm_rate": v["alarm_rate"],
                                        "fraction_ge_needed": v["fraction_ge_needed"],
                                        "threshold": v["threshold"]})
                                   for k, v in matched.items()},
                "frames_after_first_detection_median": (
                    round(float(np.median(lags)), 2) if lags else None),
                "angular_size_at_alarm_deg_median": (
                    round(float(np.nanmedian(sizes)), 3)
                    if sizes and not np.all(np.isnan(sizes)) else None),
                "confirm_cost_frames_median": (round(float(np.median(costs)), 2)
                                               if costs else None),
            })

    key_at_select = score_at
    main_rows = [r for r in rows if r["speed_m_s"] == MAIN_SPEED]
    chosen = choose_best(main_rows)
    original_row = next(r for r in main_rows if r["is_original"])
    best_prereg = choose_best([r for r in main_rows if r["preregistered"]])

    print(f"\n원 설정 alpha {original_row['alpha']} · {original_row['min_frames']}프레임: "
          f"FA<={SELECT_FA}에서 {key_at_select(original_row):.3f}")
    print(f"사전 등록 범위(1~7프레임) 최선: {best_prereg['min_frames']}프레임 "
          f"{key_at_select(best_prereg):.3f}")
    print(f"예산 전체 최선: alpha {chosen['alpha']} · {chosen['min_frames']}프레임 "
          f"{key_at_select(chosen):.3f} (사전 등록 범위 안: {chosen['preregistered']})")

    payload = {
        "stage": "f3_engineered_tuning",
        "provenance": "[확실] 결과를 본 뒤 시작한 사후 조정이다 (D126). 공학식에만 조정 "
                      "기회를 줬고, 회로 쪽 판독은 건드리지 않았다",
        "select_fa": SELECT_FA, "needed_s": NEEDED_S, "main_speed_m_s": MAIN_SPEED,
        "tuning_budget": TUNING_BUDGET, "n_candidates": len(grid),
        "original": ORIGINAL, "chosen": {k: chosen[k] for k in ("alpha", "min_frames")},
        "chosen_was_preregistered": chosen["preregistered"],
        "best_in_preregistered_range": {k: best_prereg[k] for k in ("alpha", "min_frames")},
        "rows": rows,
        "runtime_s": time.monotonic() - started,
    }
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                              encoding="utf-8")
    print(f"[tuning] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
