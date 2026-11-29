"""D463: D450 세 구간의 뜻을 가르고 **원자료에서 독립 재계산**한다 (읽기만 · 새 실행 없음).

왜 있는가 `[확실]`: 원고가 싣는 구간은 **불일치 쌍 수를 관측값에 고정한 조건부** 정확
구간인데, 본문이 그것을 "모집단 위험차의 정확 95 % 구간"처럼 읽히게 적었다(3차 재심사
지적). 세 가지를 가른다.

- **A** 정확 McNemar p (등록 판정)
- **B** 조건부 Clopper–Pearson 변환 구간: 불일치 m = b + c를 **관측값에 고정**하고
  θ = c / m의 정확 구간을 (m / n)·(2θ − 1)로 옮긴 것 — 조건부 추론이다.
- **C** Newcombe 방법 10 짝 위험차 구간 (보조)

이 글은 **에피소드 표(CSV)에서 2 × 2를 다시 세어** 셋을 모두 계산하고 기존 결과 파일의
값과 맞는지 본다. **기존 파일을 덮어쓰지 않는다** — 새 파생 파일만 쓴다.

출력: `results/p0/d463_d450_intervals.json`
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts.f4_paired_stats import paired_report  # noqa: E402

#: 원자료 쪽 표 (심사 패키지에 그대로 들어가는 것과 같은 파일)
EPISODES = ROOT / "dist/d456_review_package/data_key/d450_episodes.csv"
STORED = ROOT / "results/f4/f4_d450_confirm.json"
OUT = ROOT / "results/p0/d463_d450_intervals.json"
#: (이름, 앞 팔, 뒤 팔) — 차이는 **뒤 − 앞**이다 (기존 분석과 같은 방향)
COMPARISONS = [("primary", "G0", "TTC_d321"), ("secondary", "G1sym", "TTC_d321"),
               ("exploratory", "G0", "G1sym")]
ROUND = 5          #: 이 글이 새로 싣는 구간의 반올림 자리 (원고도 같은 자리로 적는다)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


def load_pairs() -> dict[tuple[str, str, str], dict[str, bool]]:
    """(블록, 에피소드, 환경) → 팔별 **회피 여부**. 회피 = 기록된 피격이 없음."""
    out: dict[tuple[str, str, str], dict[str, bool]] = {}
    for row in csv.DictReader(EPISODES.open(encoding="utf-8")):
        if row["has_ball"] != "1":
            continue
        key = (row["block"], row["ep"], row["env"])
        out.setdefault(key, {})[row["arm"]] = (row["hit_record"] == "0")
    return out


def table(pairs, first: str, second: str) -> tuple[int, int, int, int]:
    """2 × 2: (둘 다 회피, 앞만 회피, 뒤만 회피, 둘 다 피격)."""
    both = only1 = only2 = neither = 0
    for arms in pairs.values():
        a, b = arms[first], arms[second]
        both += a and b
        only1 += a and not b
        only2 += b and not a
        neither += (not a) and (not b)
    return both, only1, only2, neither


def main() -> int:
    pairs = load_pairs()
    stored = json.loads(STORED.read_text(encoding="utf-8"))["analysis"]
    out: dict = {
        "stage": "d463_d450_intervals",
        "note": ("[확실] 새 측정이 아니다. 에피소드 표에서 2 × 2를 다시 세어 A · B · C를 "
                 "계산하고 기존 결과 파일과 맞는지 본 것이다. 기존 파일은 바꾸지 않았다"),
        "definitions": {
            "A_mcnemar_exact_p": "등록 판정에 쓴 정확 McNemar 양측 p",
            "B_conditional_cp": ("불일치 쌍 수 m = b + c를 **관측값에 고정**하고 θ = c/m의 "
                                 "Clopper–Pearson 구간을 (m/n)(2θ − 1)로 옮긴 **조건부** 구간. "
                                 "모집단 위험차의 무조건부 구간이 아니다"),
            "C_newcombe10": ("짝 위험차의 Newcombe 방법 10 구간(보조). 무조건부 위험차를 "
                             "겨냥하지만 **환경 · 블록 군집 의존성은 보정하지 않는다**"),
        },
        "source_rows": {"file": str(EPISODES.relative_to(ROOT)), "ball_pairs": len(pairs),
                        "blocks": len({k[0] for k in pairs})},
        "rounding": f"구간은 소수 {ROUND}자리에서 반올림해 적는다",
        "comparisons": {},
    }
    mismatches = []
    for name, first, second in COMPARISONS:
        both, only1, only2, neither = table(pairs, first, second)
        rep = paired_report(both, only1, only2, neither)
        ref = stored[name]
        same = {k: (round(rep[k], 12) == round(ref[k], 12)) if isinstance(rep[k], float)
                else ([round(x, 12) for x in rep[k]] == [round(y, 12) for y in ref[k]])
                for k in ("diff_2_minus_1", "mcnemar_exact_p", "theta_ci95_exact",
                          "diff_ci95_conditional_exact", "newcombe_ci95_supplementary")}
        if not all(same.values()):
            mismatches.append({name: {k: v for k, v in same.items() if not v}})
        out["comparisons"][name] = {
            "arms": [first, second], "direction": f"{second} − {first}",
            "table": {"both_avoid": both, "only_first_avoid": only1,
                      "only_second_avoid": only2, "neither_avoid": neither},
            "diff": round(rep["diff_2_minus_1"], ROUND),
            "A_mcnemar_exact_p": rep["mcnemar_exact_p"],
            "B_conditional_cp_ci95": [round(x, ROUND) for x in rep["diff_ci95_conditional_exact"]],
            "C_newcombe_ci95": [round(x, ROUND) for x in rep["newcombe_ci95_supplementary"]],
            "matches_stored_result_file": same,
        }
    out["recomputation_matches_stored"] = not mismatches
    out["mismatches"] = mismatches
    out["_provenance"] = {
        "source": f"{EPISODES.relative_to(ROOT)} (원자료 에피소드 표) + scripts/f4_paired_stats.py",
        "script": "scripts/d463_d450_intervals.py", "run_id": "d463_intervals",
        "generating_commit_inferred": _git("rev-parse", "--short=12", "HEAD"),
        "collected_at_commit": _git("rev-parse", "--short=7", "HEAD"),
        "collected_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "trimmed_keys": [],
        "note": "[확실] 기존 결과 파일(f4_d450_confirm.json)은 읽기만 했다",
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote results/p0/{OUT.name}")
    for name, rec in out["comparisons"].items():
        print(f"  {name:12s} {rec['direction']:18s} diff {rec['diff']:+.5f} "
              f"| B {rec['B_conditional_cp_ci95']} | C {rec['C_newcombe_ci95']}")
    print("기존 결과 파일과 일치:", out["recomputation_matches_stored"])
    return 0 if out["recomputation_matches_stored"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
