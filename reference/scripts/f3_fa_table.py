"""헛경보와 폐루프 성적의 관계 표 (D174, 사용자 요청 2026-10-22).

묻는 것: **⑥이 앞서는 이유가 헛경보·자기운동 민감도인가?**

자료는 관문 실행이 남긴 두 파일이다 - 새로 돌리지 않는다:

- `reports/f3_rule_gate.json`: 입력별 폐루프 회피율·대리 회피율·쪽 뒤집힘 평균
- `reports/f3_closed_loop_records.json`: **에피소드별** 기록(경보 여부·이동 상태·
  결과). 경보가 없던 에피소드도 줄로 있으므로 분모가 온전하다(규칙 5)

내놓는 것 (입력당 한 줄):

| 칸 | 뜻 |
|---|---|
| `avoid_rate` | 폐루프 사람 규칙 회피율 (관문) |
| `false_alarm_rate_per_episode` | 공 없는 에피소드에서 경보가 **한 번이라도** 켠 비율 + 윌슨 구간 |
| `false_alarm_by_movement` | 그 비율을 **로봇 이동 상태별로** 나눈 것 |
| `avoid_true_alarm` / `avoid_false_alarm` | 공 있는 에피소드를 **경보가 발사 뒤였나(참) / 발사 전이었나(설익음)**로 갈라 본 회피율 |
| `avoid_no_alarm` | 경보가 아예 없던 공 에피소드의 회피율 (규칙은 가만히 있는다) |
| `side_flips_mean` | 경보 중 보고된 쪽이 바뀐 횟수 평균 (후보 2) |
| `surrogate_gap` | 대리 − 폐루프 |

그리고 **순위 비교**를 적는다: 헛경보율 순위와 회피율 순위가 맞는지. 다섯 입력뿐이라
p값은 적지 않고 **순서만** 비교한다 (규칙 6: 꾸민 숫자를 쓰지 않는다).

    python scripts/f3_fa_table.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CLOSED_LOOP = "폐루프 (실제 감지기)"


def wilson(count: int, total: int):
    from scripts.f1_logic import _wilson

    if not total:
        return None
    return [round(float(x), 4) for x in _wilson(int(count), int(total))]


def rate(count: int, total: int):
    return None if not total else round(count / total, 4)


def false_alarm_rows(rows, detector: str) -> dict:
    """공 없는 에피소드: 경보가 켠 비율 (전체·이동 상태별)."""
    from scripts.f3_surrogate import MOVEMENT_STATES

    nulls = [r for r in rows if r.get("detector") == detector
             and not r.get("has_ball")]
    fired = [r for r in nulls if r.get("alarmed")]
    by_state = {}
    for state in MOVEMENT_STATES:
        bucket = [r for r in nulls if str(r.get("movement_state")) == state]
        by_state[state] = {"n": len(bucket),
                           "false_alarm_rate": rate(sum(1 for r in bucket
                                                        if r.get("alarmed")),
                                                    len(bucket))}
    return {"n_null_episodes": len(nulls), "n_false_alarm": len(fired),
            "false_alarm_rate_per_episode": rate(len(fired), len(nulls)),
            "ci95": wilson(len(fired), len(nulls)),
            "false_alarm_by_movement": by_state}


def avoid_by_alarm(rows, detector: str) -> dict:
    """공 있는 에피소드를 경보의 성격으로 갈라 회피율을 본다.

    결과(`hit`)가 줄에 없으면 **세지 않고 분모에 적는다**(규칙 5) - 그 줄은
    결과를 합치기 전의 실행에서 온 것이다.
    """
    balls = [r for r in rows if r.get("detector") == detector and r.get("has_ball")]
    groups = {"avoid_true_alarm": [], "avoid_false_alarm": [], "avoid_no_alarm": []}
    missing = 0
    for row in balls:
        if "hit" not in row:
            missing += 1
            continue
        if not row.get("alarmed"):
            groups["avoid_no_alarm"].append(row)
        elif row.get("pre_launch"):
            groups["avoid_false_alarm"].append(row)      # 발사 전 = 설익은 경보
        else:
            groups["avoid_true_alarm"].append(row)
    out = {"n_ball_episodes": len(balls), "n_without_outcome": missing}
    for name, bucket in groups.items():
        avoided = sum(1 for r in bucket if not r.get("hit"))
        out[name] = {"n": len(bucket), "avoid_rate": rate(avoided, len(bucket)),
                     "ci95": wilson(avoided, len(bucket))}
    return out


def order(rows, key: str, *, reverse: bool = True) -> list[str]:
    """그 칸으로 매긴 순위 (없는 값은 뒤로)."""
    present = [r for r in rows if r.get(key) is not None]
    return [str(r["detector"]) for r in sorted(present, key=lambda r: float(r[key]),
                                               reverse=reverse)]


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="헛경보 대 폐루프 회피율 (D174)")
    parser.add_argument("--gate", default=str(PROJECT_ROOT / "reports"
                                              / "f3_rule_gate.json"))
    parser.add_argument("--records", default=str(PROJECT_ROOT / "reports"
                                                 / "f3_closed_loop_records.json"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports"
                                             / "f3_fa_table.json"))
    args = parser.parse_args(argv)

    gate = json.loads(Path(args.gate).read_text(encoding="utf-8"))
    records = json.loads(Path(args.records).read_text(encoding="utf-8")).get("rows", [])
    closed = [r for r in gate.get("rows", []) if r.get("signal") == CLOSED_LOOP]
    surrogate = {r.get("detector"): r for r in gate.get("rows", [])
                 if str(r.get("signal", "")).startswith("대리 신호 (full")
                 or r.get("signal") == "대리 신호"}

    rows = []
    for row in closed:
        detector = str(row.get("detector"))
        sur = surrogate.get(detector) or {}
        gap = (None if sur.get("avoid_rate") is None
               else round(float(sur["avoid_rate"]) - float(row["avoid_rate"]), 4))
        rows.append({"detector": detector,
                     "avoid_rate": row.get("avoid_rate"),
                     "ci95": row.get("ci95"),
                     "side_flips_mean": row.get("side_flips_mean"),
                     "command_sum_mean_null": row.get("command_sum_mean_null"),
                     "surrogate_avoid_rate": sur.get("avoid_rate"),
                     "surrogate_gap": gap,
                     **false_alarm_rows(records, detector),
                     **avoid_by_alarm(records, detector)})

    comparison = {
        "by_avoid_rate": order(rows, "avoid_rate"),
        "by_false_alarm_rate": order(rows, "false_alarm_rate_per_episode",
                                     reverse=False),
        "by_side_flips": order(rows, "side_flips_mean", reverse=False),
        "by_surrogate_gap": order(rows, "surrogate_gap", reverse=False)}
    comparison["false_alarm_explains_order"] = (
        comparison["by_avoid_rate"] == comparison["by_false_alarm_rate"])
    comparison["side_flips_explains_order"] = (
        comparison["by_avoid_rate"] == comparison["by_side_flips"])
    payload = {"stage": "f3_fa_table", "registered": "D174", "rows": rows,
               "order_comparison": comparison,
               "sources": {"gate": str(args.gate), "records": str(args.records),
                           "closed_loop": gate.get("closed_loop")},
               "note": ("[확실] 새로 돌린 것이 없다 - 관문 실행이 남긴 기록을 다시 "
                        "읽은 표다. 입력이 다섯뿐이므로 **순서만** 비교하고 p값은 "
                        "적지 않는다. 사람 규칙은 경보 전까지 정지하므로(D174) "
                        "이동 상태별 분해에서 '정지'가 대부분이 된다")}
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    for row in rows:
        print(f"  {row['detector']:>16}: 회피 {row['avoid_rate']} · 에피소드 헛경보 "
              f"{row['false_alarm_rate_per_episode']} {row['ci95']} · 쪽 뒤집힘 "
              f"{row['side_flips_mean']} · 간격 {row['surrogate_gap']}")
    print(f"[순위] 회피 {comparison['by_avoid_rate']}")
    print(f"       헛경보 적은 순 {comparison['by_false_alarm_rate']} "
          f"(설명 {comparison['false_alarm_explains_order']})")
    print(f"       뒤집힘 적은 순 {comparison['by_side_flips']} "
          f"(설명 {comparison['side_flips_explains_order']})")
    print(f"[fa-table] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
