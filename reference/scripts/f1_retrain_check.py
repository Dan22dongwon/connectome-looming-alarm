"""재학습 체크포인트가 D79의 합격 기준을 통과했는가 (측정 결과를 모아 판정만 한다).

    python scripts/f1_retrain_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f1_logic as f1            # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
STEPS = ("0.005", "0.00125")


def gather() -> dict:
    """두 물리 스텝의 T05·기동성 보고에서 기준에 쓰는 값만 뽑는다."""
    t05 = {}
    for dt in STEPS:
        payload = json.loads((REPORTS / f"retrain_t05_{dt}.json").read_text(encoding="utf-8"))
        t05[dt] = int(payload["verdict"]["n_terminated"])
    # 기동성은 더 촘촘한 쪽(F-1 물리 스텝)으로 판정하고 다른 쪽은 함께 적는다
    rows = {dt: {r["command"]: r for r in json.loads(
        (REPORTS / f"retrain_mobility_{dt}.json").read_text(encoding="utf-8"))["rows"]}
        for dt in STEPS}
    judge = rows["0.00125"]
    return {
        "t05_terminations": t05,
        "cleared_fraction": {"left": judge["vy_left"]["cleared_within_criterion_s"],
                             "right": judge["vy_right"]["cleared_within_criterion_s"]},
        "steady_vy": {"left": judge["vy_left"]["steady_vy_b"],
                      "right": judge["vy_right"]["steady_vy_b"]},
        "forward_0p8_m": judge["vx_forward"]["displacement_at_0p8s_m"],
        "fall_rate_lateral": max(judge["vy_left"]["fall_rate_tilt45"],
                                 judge["vy_right"]["fall_rate_tilt45"]),
        "_both_steps": {dt: {k: {"cleared_within_0p6s": v["cleared_within_criterion_s"],
                                 "steady_vy": v["steady_vy_b"],
                                 "disp_0p8s": v["displacement_at_0p8s_m"],
                                 "fall_tilt45": v["fall_rate_tilt45"]}
                             for k, v in rows[dt].items()} for dt in STEPS},
    }


def main() -> int:
    measured = gather()
    verdict = f1.retrain_verdict(measured)
    out = {"checkpoint": (REPORTS / "train_lateral_checkpoint.txt").read_text().strip(),
           "measured": measured, "verdict": verdict,
           "criteria_source": "docs/decisions.md D79 (실행 전 커밋)"}
    (REPORTS / "retrain_verdict.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, ok in verdict["criteria"].items():
        print(f"  {name:<14s} {'통과' if ok else '미달'}")
    print(f"\n종합: {'통과' if verdict['passed'] else '미달'} -> reports/retrain_verdict.json")
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
