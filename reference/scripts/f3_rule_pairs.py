"""1차 **사람 규칙** 폐루프 표의 짝 차이와 구간 (D269 · 논문 인용용).

새로 돌리는 것이 없다 - `results/f3_main/f3_rule_gate.json`(등록 보정, 학습 없음)의
입력별 회피율과 공 수에서 짝 차이를 낸다. 구간은 **독립 가정**의 정규 근사이므로
`[추정]`이다 - 같은 공을 짝으로 쓴 구간이 아니다(1차 규칙 회는 공별 기록을 등록 보정
아래에서 남기지 않았다).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SOURCE = PROJECT_ROOT / "results" / "f3_main" / "f3_rule_gate.json"
PAIRS = (("circuit_pattern", "circuit_shuffled", "②−③ (H2 배선 구조)"),
         ("circuit_gf", "circuit_pattern", "⑥−② (판독 차이)"),
         ("engineered", "circuit_pattern", "④−② (공학 대 생물)"),
         # D288: 기하를 바꿔도 변하지 않은 짝 - 재촬영 전후를 나란히 보려고 넣는다
         ("circuit_gf", "circuit_shuffled", "⑥−③ (GF 대 구조 대조)"))


def load_rule_table(path: Path = SOURCE) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rates, counts = {}, {}
    for row in payload["rows"]:
        if row.get("signal") == "폐루프 (실제 감지기)":
            counts[row["detector"]] = int(row["n_ball"])
        if row.get("signal") == "충실도 (D160 기준 (나))":
            rates[row["detector"]] = float(row["closed_loop"])
    missing = set(rates) ^ set(counts)
    if missing:
        raise SystemExit(f"회피율과 공 수가 맞지 않는다: {sorted(missing)}")
    return {"rates": rates, "counts": counts}


def pair_difference(rates, counts, a: str, b: str) -> dict:
    pa, pb = rates[a], rates[b]
    na, nb = counts[a], counts[b]
    se = math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
    point = pa - pb
    lo, hi = point - 1.96 * se, point + 1.96 * se
    return {"a": a, "b": b, "p_a": round(pa, 4), "p_b": round(pb, 4),
            "n_a": na, "n_b": nb,
            "point": round(point, 4), "se": round(se, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "excludes_zero": bool(lo > 0 or hi < 0)}


def balls_needed(point: float, p_mean: float) -> int:
    """그 차이를 95 %로 가르는 데 필요한 공 수 (감지기당, 독립 가정)."""
    if point == 0:
        raise ValueError("차이가 0이면 필요 공 수가 정의되지 않는다")
    se_target = abs(point) / 1.96
    return int(round(2 * p_mean * (1 - p_mean) / se_target ** 2))


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="1차 규칙 표의 짝 차이 (D269)")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_rule_pairs.json"))
    parser.add_argument("--source", default=str(SOURCE),
                        help="규칙 표 파일 (D283 재촬영 표를 넣으면 그 표의 짝 차이)")
    args = parser.parse_args(argv)

    source = Path(args.source)
    table = load_rule_table(source)
    rates, counts = table["rates"], table["counts"]
    pairs = {}
    for a, b, label in PAIRS:
        row = pair_difference(rates, counts, a, b)
        row["label"] = label
        row["balls_needed_per_detector"] = balls_needed(
            row["point"], (row["p_a"] + row["p_b"]) / 2)
        pairs[f"{a}-{b}"] = row
    pooled = {}
    for cells in (8,):
        n = 575 * cells
        se = math.sqrt(2 * 0.19 * 0.81 / n)
        pooled[f"cells_{cells}_balls_{n}"] = {
            "n_balls": n, "se_diff": round(se, 4),
            "half_width_95": round(1.96 * se, 4)}
    report = {
        "stage": "f3_rule_pairs",
        "source": str(source),
        "note": "[확실] 점추정은 그 표의 값이다. [추정] 구간은 **독립 가정** 정규 근사이고 "
                "같은 공 짝 비교가 아니다 - 2차는 같은 공으로 짝 비교한다 (D263 · D269)",
        "rates": {k: round(v, 4) for k, v in rates.items()},
        "n_ball": counts,
        "pairs": pairs,
        "pooled_resolution": pooled,
        "registered": "D269",
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    for key, row in pairs.items():
        print(f"{row['label']:20s} {row['point']:+.4f} {row['ci95']} "
              f"0 미포함 {row['excludes_zero']} · 필요 공 {row['balls_needed_per_detector']:,}")
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
