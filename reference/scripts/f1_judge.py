"""F-1 판정: 사전 등록 기준으로 회피율을 비교한다 (`docs/plan_dodge.md` 5-6).

> 어떤 (동작, 선행 시간) 조합에서 회피율이 "동작 없음" 대비 높고 95 % 구간이 겹치지 않는다.

구간은 P-4와 같은 Wilson 95 %이고 판정은 `f1_logic.judge_dodge`가 한다(테스트 있음).
방향은 합산하고(세 방향 192환경), 방향별 표도 함께 적는다.

    python scripts/f1_judge.py reports/f1_main.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f1_logic as f1            # noqa: E402


def collect(rows: list[dict], by_bearing: bool = False) -> dict:
    """(속도, [방향,] 동작, 선행) -> 합산 (피격, 전체)."""
    out: dict[tuple, list[int]] = {}
    for r in rows:
        key = ((r["speed_m_s"], r["bearing_deg"], r["action"], r["lead_s"]) if by_bearing
               else (r["speed_m_s"], r["action"], r["lead_s"]))
        acc = out.setdefault(key, [0, 0])
        acc[0] += int(r["n_hit"])
        acc[1] += int(r["n_envs"])
    return out


def main(argv=None) -> int:
    path = Path((argv or sys.argv[1:])[0])
    payload = json.loads(path.read_text(encoding="utf-8"))
    totals = collect(payload["rows"])
    speeds = sorted({k[0] for k in totals})
    lines, verdicts = [], []
    for speed in speeds:
        base = totals.get((speed, "none", None))
        if base is None:
            continue
        lines.append(f"\n## {speed:.0f} m/s  (동작 없음 피격 {base[0]}/{base[1]} "
                     f"= 회피 {1 - base[0] / base[1]:.3f})")
        lines.append("| 동작 | 선행 s | 피격 | 회피율 | 95 % 구간 | 이득 | 구간 겹침 | 판정 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for (sp, action, lead), (hit, n) in sorted(totals.items(), key=lambda kv: str(kv[0])):
            if sp != speed or action == "none":
                continue
            judged = f1.judge_dodge((base[0], base[1]), (hit, n))
            verdicts.append({"speed_m_s": speed, "action": action, "lead_s": lead,
                             "n_hit": hit, "n_envs": n, **judged})
            lines.append(
                f"| {action} | {lead} | {hit}/{n} | {judged['avoid_with']:.3f} | "
                f"[{judged['ci95_avoid_with'][0]:.3f}, {judged['ci95_avoid_with'][1]:.3f}] | "
                f"{judged['gain']:+.3f} | {'겹침' if judged['overlap'] else '아니오'} | "
                f"{'**통과**' if judged['passed'] else '미달'} |")
    # 방향별 표 (정면은 전진이 공 쪽이라 기하가 다르다)
    per_dir = collect(payload["rows"], by_bearing=True)
    dir_rows = []
    for (sp, bearing, action, lead), (hit, n) in sorted(per_dir.items(), key=lambda kv: str(kv[0])):
        if action == "none":
            continue
        base = per_dir.get((sp, bearing, "none", None))
        if base is None:
            continue
        judged = f1.judge_dodge((base[0], base[1]), (hit, n))
        dir_rows.append({"speed_m_s": sp, "bearing_deg": bearing, "action": action,
                         "lead_s": lead, "n_hit": hit, "n_envs": n, **judged})
    best_per_dir: dict[tuple, dict] = {}
    for row in dir_rows:
        key = (row["speed_m_s"], row["bearing_deg"])
        if key not in best_per_dir or row["gain"] > best_per_dir[key]["gain"]:
            best_per_dir[key] = row
    lines.append("\n## 속도·방향별 '피할 수 있는 한계' (가장 나은 조합)")
    lines.append("| 속도 | 방위 | 최선 조합 | 회피율 | 동작 없음 | 이득 | 판정 |")
    lines.append("|---|---|---|---|---|---|---|")
    for (sp, bearing), row in sorted(best_per_dir.items()):
        lines.append(f"| {sp:.0f} m/s | {bearing:+.0f}° | {row['action']} 선행 {row['lead_s']} s | "
                     f"{row['avoid_with']:.3f} | {row['avoid_without']:.3f} | "
                     f"{row['gain']:+.3f} | {'**통과**' if row['passed'] else '미달'} |")

    passed = [v for v in verdicts if v["passed"]]
    summary = {"n_combinations": len(verdicts), "n_passed": len(passed),
               "passed": passed,
               "best": max(verdicts, key=lambda v: v["gain"]) if verdicts else None,
               "criterion": "회피율 > 동작 없음 + Wilson 95 % 구간 비중첩 (사전 등록 5-6)"}
    out_json = path.with_name(path.stem + "_judged.json")
    out_json.write_text(json.dumps({"source": str(path), "verdicts": verdicts,
                                    "per_direction": dir_rows,
                                    "best_per_direction": list(best_per_dir.values()),
                                    "summary": summary}, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print("\n".join(lines))
    print(f"\n조합 {len(verdicts)}개 중 **{len(passed)}개 통과** -> {out_json}")
    if summary["best"]:
        b = summary["best"]
        print(f"최대 이득: {b['action']} 선행 {b['lead_s']} s @ {b['speed_m_s']:.0f} m/s "
              f"= {b['gain']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
