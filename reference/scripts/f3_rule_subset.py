"""폐루프 기록에서 **보고에 쓰는 숫자**를 뽑는다 (D288 · D289). 새로 돌리는 것은 없다.

세 가지를 낸다:

1. **같은 예산 부분표** - D283 실행기가 `--episodes 32`로 돌아 1차 등록 표(16편)보다
   걸음 예산이 두 배였다. 환경마다 누적 걸음이 1차 예산에 닿을 때까지만 세어, **같은
   예산**의 회피율을 같이 적는다 (점추정이 예산 때문에 움직인 것이 아님을 보이려고).
2. **경보 분해** - 경보율 · 경보가 켜졌을 때와 안 켜졌을 때의 회피율 · 무공 에피소드의
   헛경보. 회피율은 **공 있는 에피소드만** 세므로 헛경보를 벌하지 않는다 (D116·D289).
3. **짝 가능성** - 1차 모드는 감지기마다 조기 종료가 달라 공 목록이 어긋난다(D142).
   (환경, 에피소드)가 같고 **방위까지 같은** 칸이 몇 개인지 세어, 짝 비교가 가능한지
   숫자로 남긴다.

실패는 분모에 남긴다 (규칙 5) - 놓침·넘어짐을 빼지 않는다.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: 1차 등록 표의 걸음 예산: `--episodes 16` × 에피소드 길이 160 (D288)
FIRST_BUDGET_STEPS = 16 * 160


def by_detector(rows) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        out[row["detector"]].append(row)
    return dict(out)


def budget_cut(rows, limit: int = FIRST_BUDGET_STEPS) -> list[dict]:
    """환경마다 누적 걸음이 `limit`에 닿기 전까지의 에피소드 (닫힌 순서대로)."""
    used: collections.Counter = collections.Counter()
    kept = []
    for row in rows:
        env = row["env_id"]
        if used[env] >= limit:
            continue
        used[env] += int(row.get("episode_steps") or 0)
        kept.append(row)
    return kept


def _rate(hit_free: int, n: int):
    return round(hit_free / n, 4) if n else None


def summarise(rows, limit: int = FIRST_BUDGET_STEPS) -> dict:
    """감지기마다 회피율·경보 분해·같은 예산 부분표."""
    out = {}
    for det, group in by_detector(rows).items():
        ball = [r for r in group if r.get("has_ball")]
        null = [r for r in group if not r.get("has_ball")]
        alarmed = [r for r in ball if r.get("alarmed")]
        silent = [r for r in ball if not r.get("alarmed")]
        fa = sum(1 for r in null if r.get("alarmed"))
        cut_ball = [r for r in budget_cut(group, limit) if r.get("has_ball")]
        out[det] = {
            "n_episodes": len(group), "n_ball": len(ball), "n_null": len(null),
            "avoid_rate": _rate(sum(1 for r in ball if not r.get("hit")), len(ball)),
            "alarm_rate": _rate(len(alarmed), len(ball)),
            "avoid_rate_when_alarmed": _rate(
                sum(1 for r in alarmed if not r.get("hit")), len(alarmed)),
            "avoid_rate_when_silent": _rate(
                sum(1 for r in silent if not r.get("hit")), len(silent)),
            "false_alarms": fa, "false_alarm_rate": _rate(fa, len(null)),
            "same_budget": {
                "limit_steps_per_env": limit, "n_ball": len(cut_ball),
                "avoid_rate": _rate(sum(1 for r in cut_ball if not r.get("hit")),
                                    len(cut_ball))},
        }
    return out


def pairable(rows, a: str, b: str) -> dict:
    """두 감지기가 **같은 공**을 본 칸이 몇 개인가 (짝 비교 가능성, D142)."""
    groups = by_detector(rows)
    left = {(r["env_id"], r["episode_index"]): r for r in groups.get(a, [])}
    right = {(r["env_id"], r["episode_index"]): r for r in groups.get(b, [])}
    common = set(left) & set(right)
    same = [k for k in common
            if left[k].get("bearing_deg") == right[k].get("bearing_deg")
            and bool(left[k].get("has_ball")) == bool(right[k].get("has_ball"))]
    with_ball = [k for k in same if left[k].get("has_ball")]
    return {"a": a, "b": b, "common_cells": len(common), "same_scene": len(same),
            "same_scene_with_ball": len(with_ball),
            "note": "[확실] `same_scene_with_ball`이 0이면 그 두 감지기는 **같은 공을 "
                    "하나도 공유하지 않는다** - 짝 차이를 짝으로 낼 수 없다 (D142)"}


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="폐루프 기록의 부분표·경보 분해 (D288)")
    parser.add_argument("--records", required=True, help="f3_rule_gate --dump-closed-loop 산출물")
    parser.add_argument("--budget-steps", type=int, default=FIRST_BUDGET_STEPS,
                        dest="budget_steps", help="환경별 걸음 상한 (1차 예산)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    payload = json.loads(Path(args.records).read_text(encoding="utf-8"))
    rows = payload["rows"] if isinstance(payload, dict) else payload
    detectors = sorted(by_detector(rows))
    report = {
        "stage": "f3_rule_subset",
        "source": args.records,
        "n_rows": len(rows),
        "budget_steps_per_env": args.budget_steps,
        "detectors": summarise(rows, args.budget_steps),
        "pairable": {f"{a}-{b}": pairable(rows, a, b)
                     for a, b in (("circuit_pattern", "circuit_shuffled"),
                                  ("circuit_gf", "circuit_pattern"))
                     if a in detectors and b in detectors},
        "registered": "D288",
        "note": "[확실] 새 실행 없음 - 폐루프 기록을 세기만 했다. 회피율은 공 있는 "
                "에피소드만 세므로 **헛경보를 벌하지 않는다** (D116·D289).",
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    for det, got in report["detectors"].items():
        print(f"{det:>18s} 회피 {got['avoid_rate']} (공 {got['n_ball']}) · "
              f"같은 예산 {got['same_budget']['avoid_rate']} ({got['same_budget']['n_ball']}) · "
              f"경보율 {got['alarm_rate']} · 헛경보 {got['false_alarm_rate']}")
    for key, got in report["pairable"].items():
        print(f"{key}: 공통 {got['common_cells']} · 같은 장면 {got['same_scene']} · "
              f"그중 공 있는 칸 {got['same_scene_with_ball']}")
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
