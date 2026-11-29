"""D233 (ㄷ) 가설 지표 (등록된 표 4) `[탐색]` — GPU 0 · 새 실행 없음.

**무엇을 재는가** (D233 ② (ㄷ)의 등록 문안 그대로): 감지기별 **이른 경보 비율**
(`remaining_s >= 0.43`) · **방향 정답률** · **회피율**을 v1(1차 제어기)과 v2(2차
제어기)에서 각각 내고, (이른 경보, 회피)와 (방향, 회피)의 **Spearman**을 감지기
다섯 점에서 **구간 없이** 적는다. 등록된 예측은 v1 → v2에서 **방향–회피 연관이
커지고 이른 경보–회피 연관이 작아진다**이고, 반대로 나오면 틀렸다고 적는다.

**자는 D199·D221과 같다** `[확실]`: 세 축은 `f3_gap_cause.summarise`가 세는 값이다
(이른 경보 분모 = 경보한 공 중 `remaining_s`가 있는 줄 · 방향 분모 = 경보한 공).

**어느 기록을 v1·v2로 쓰는가** `[확실: 선택을 적는다]`

- v1 = 1차 **사람 규칙 폐루프** 기록. ⑥·②·③은 D160 관문의 기록(`f3_closed_loop_records`),
  ④·⑦은 **D322의 고친 재측정**(`f3_rule_gate_d321_first_records`)이다 — D315 결함이
  닿은 옛 ④·⑦ 값은 쓰지 않는다. 두 묶음은 **다른 회**이므로 ⑥·②·③에서 두 회의
  회피율 차(≤ 0.012)를 `v1_run_offset`에 적는다.
- v2 = 2차 **실험 C 주 판독**. ⑥·②·③은 원 실행(`f3_expC_records_*`), ④·⑦은 D322의
  재측정(`f3_expC_d321_records_main_{eng,ttc}_*`)이다. 기본값은 **판정 7칸의 칸 평균**
  (바닥 칸 4.4 m·중앙 제외, D311·D316과 같은 칸 묶음)이고, 8칸·공 합산도 함께 적는다.

**구간을 붙이지 않는다** `[확실]`: 점이 감지기 다섯 개뿐이고 D233이 "구간 없이
`[탐색]`"으로 등록했다. 판정에 쓰지 않는다.

    python scripts/f3_hypothesis_metric.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f3_cause_cells as cc                      # noqa: E402
from scripts import f3_gap_cause as gc                        # noqa: E402
from scripts.f3_expC_table import CELLS, FLOOR, MARK, ORDER   # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
OUT = REPORTS / "f3_hypothesis_metric.json"

#: 정면 띠 경계 (D301·D309: 이 안에서는 쪽을 알 수 없어 방향 정답률이 우연 수준이다)
FRONTAL_DEG = 5.0
#: 세 축 - 이름은 `f3_gap_cause.summarise`의 칸 이름이다
AXES = ("lead_share_at_or_above", "direction_correct_share", "avoid_rate")
#: 등록된 Spearman 짝 (D233 (ㄷ))
PAIRS = (("lead_share_at_or_above", "avoid_rate"),
         ("direction_correct_share", "avoid_rate"))

#: v1 기록. ④·⑦은 **고친 재측정**(D322)을 쓴다
V1_RECORDS = {"circuit_gf": "f3_closed_loop_records.json",
              "circuit_pattern": "f3_closed_loop_records.json",
              "circuit_shuffled": "f3_closed_loop_records.json",
              "engineered": "f3_rule_gate_d321_first_records.json",
              "ttc_integrator": "f3_rule_gate_d321_first_records.json"}
#: v1의 **결함 값**(D315) - 민감도로만 적는다
V1_DEFECT_RECORDS = {"engineered": "f3_closed_loop_records.json",
                     "ttc_integrator": "f3_closed_loop_records.json"}
#: v2 실험 C 주 판독 기록. ④·⑦은 D322 재측정 파일이 따로 있다
V2_D321 = {"engineered": "eng", "ttc_integrator": "ttc"}


#: 1차 **등록 규칙 표**(D269가 인용한 표). v1 기록 묶음과 다른 회이므로 차를 적는다
V1_TABLE = PROJECT_ROOT / "results" / "f3_main" / "f3_rule_gate.json"


def v1_run_offset() -> dict:
    """v1 기록 묶음과 1차 **등록 규칙 표**의 회피율 차 (⑥·②·③).

    왜 적는가 `[확실]`: 세 축은 에피소드 기록이 있는 회(`f3_closed_loop_records`)에서만
    셀 수 있는데, 논문이 인용하는 1차 회피율은 **등록 규칙 표**의 값이다. 두 회는 같은
    설정의 다른 실행이므로 그 차를 숨기지 않고 적는다.
    """
    table = json.loads(V1_TABLE.read_text(encoding="utf-8"))
    published = {row["detector"]: row["avoid_rate"] for row in table["rows"]
                 if str(row.get("signal", "")).startswith("폐루프")}
    rows = _rows("f3_closed_loop_records.json")
    out = {}
    for detector in ("circuit_gf", "circuit_pattern", "circuit_shuffled"):
        measured = axes_of(_mine(rows, detector))["avoid_rate"]
        out[detector] = {"records_run": measured,
                         "registered_table": published.get(detector),
                         "difference": (None if measured is None
                                        or published.get(detector) is None
                                        else round(published[detector] - measured, 4))}
    return out


def _rows(name: str) -> list[dict]:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))["rows"]


def _mine(rows: Sequence[Mapping[str, Any]], detector: str) -> list[dict]:
    return [dict(r) for r in rows if r.get("detector") == detector]


def v2_record_name(detector: str, cell: tuple[str, str]) -> str:
    distance, aim = cell
    if detector in V2_D321:
        return f"f3_expC_d321_records_main_{V2_D321[detector]}_d{distance}_off{aim}.json"
    return f"f3_expC_records_d{distance}_off{aim}.json"


def axes_of(rows: Sequence[Mapping[str, Any]], *, frontal_only_outside: bool = False) -> dict:
    """세 축을 `f3_gap_cause.summarise`로 센다. 결측은 `None`으로 남긴다 (규칙 5)."""
    use = list(rows)
    if frontal_only_outside:
        use = [r for r in use if not r.get("has_ball")
               or abs(float(r.get("bearing_deg") or 0.0)) >= FRONTAL_DEG]
    summary = gc.summarise(use)
    out = {axis: summary.get(axis) for axis in AXES}
    out["n_ball"] = summary["n_ball"]
    out["n_lead_defined"] = summary["n_lead_defined"]
    out["true_alarm_rate"] = summary["true_alarm_rate"]
    return out


def _mean(values: Sequence[float | None]) -> float | None:
    got = [v for v in values if v is not None]
    if len(got) != len(values) or not got:
        return None
    return round(sum(got) / len(got), 4)


def v1_table(records: Mapping[str, str] = V1_RECORDS) -> dict:
    cache: dict[str, list[dict]] = {}
    out = {}
    for detector in ORDER:
        name = records.get(detector) or V1_RECORDS[detector]
        rows = cache.setdefault(name, _rows(name))
        got = axes_of(_mine(rows, detector))
        got["records"] = name
        got["direction_correct_share_outside_frontal"] = axes_of(
            _mine(rows, detector), frontal_only_outside=True)["direction_correct_share"]
        out[detector] = got
    return out


def v2_table(*, cells: Sequence[tuple[str, str]]) -> dict:
    """칸마다 세고 **칸 평균**(기본)과 **공 합산**을 함께 낸다."""
    out = {}
    for detector in ORDER:
        per_cell = {}
        pooled_rows: list[dict] = []
        for cell in cells:
            rows = _mine(_rows(v2_record_name(detector, cell)), detector)
            per_cell[f"d{cell[0]}_off{cell[1]}"] = axes_of(rows)
            pooled_rows.extend(rows)
        cell_mean = {axis: _mean([c[axis] for c in per_cell.values()]) for axis in AXES}
        pooled = axes_of(pooled_rows)
        out[detector] = {
            "per_cell": per_cell,
            **cell_mean,
            "pooled": {axis: pooled[axis] for axis in AXES},
            "n_ball": pooled["n_ball"],
            "n_lead_defined": pooled["n_lead_defined"],
            "direction_correct_share_outside_frontal":
                axes_of(pooled_rows, frontal_only_outside=True)["direction_correct_share"],
        }
    return out


def spearmans(table: Mapping[str, Mapping[str, Any]], *,
              direction_key: str = "direction_correct_share") -> dict:
    out = {}
    for x_axis, y_axis in PAIRS:
        key = direction_key if x_axis == "direction_correct_share" else x_axis
        xs = [table[d].get(key) for d in ORDER]
        ys = [table[d].get(y_axis) for d in ORDER]
        pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
        out[f"{x_axis}~{y_axis}"] = {
            "n_points": len(pairs),
            "spearman": cc._spearman([p[0] for p in pairs], [p[1] for p in pairs]),
            "pearson": cc._pearson([p[0] for p in pairs], [p[1] for p in pairs]),
            "x": {d: table[d].get(key) for d in ORDER},
            "y": {d: table[d].get(y_axis) for d in ORDER},
        }
    return out


def verdict(v1: Mapping[str, Any], v2: Mapping[str, Any]) -> dict:
    """등록된 예측(D233 (ㄷ))을 그대로 맞대어 본다. 어느 쪽이 나와도 그대로 적는다."""
    lead = ("lead_share_at_or_above~avoid_rate", "이른 경보–회피")
    direction = ("direction_correct_share~avoid_rate", "방향–회피")
    got = {}
    for key, label in (lead, direction):
        a, b = v1[key]["spearman"], v2[key]["spearman"]
        got[key] = {"label": label, "v1": a, "v2": b,
                    "abs_v1": None if a is None else round(abs(a), 4),
                    "abs_v2": None if b is None else round(abs(b), 4),
                    "abs_change": (None if a is None or b is None
                                   else round(abs(b) - abs(a), 4))}
    rose = got[direction[0]]["abs_change"]
    fell = got[lead[0]]["abs_change"]
    if rose is None or fell is None:
        held = None
    else:
        held = rose > 0 and fell < 0
    return {"per_pair": got,
            "prediction": ("v1 → v2에서 방향–회피 연관이 커지고 이른 경보–회피 연관이 "
                           "작아진다 (D233 (ㄷ), 결과 보기 전 등록)"),
            "prediction_holds": held,
            "note": ("[탐색] 점 다섯 개의 Spearman은 값이 띄어 움직인다 "
                     "(0.1 · 0.3 · 0.5 · 0.7 · 0.9 · 1.0 같은 몇 가지뿐) - "
                     "크기 변화는 순위가 몇 칸 바뀌었다는 뜻이고 세기가 아니다")}


def build() -> dict:
    judge_cells = [c for c in CELLS if c not in FLOOR]
    v1 = v1_table()
    v1_defect = v1_table({**V1_RECORDS, **V1_DEFECT_RECORDS})
    v2_7 = v2_table(cells=judge_cells)
    v2_8 = v2_table(cells=CELLS)
    offset = v1_run_offset()
    sp_v1, sp_v2 = spearmans(v1), spearmans(v2_7)
    return {
        "stage": "f3_hypothesis_metric", "registered": "D233 (ㄷ)", "mark": "[탐색]",
        "lead_threshold_s": gc.LEAD_THRESHOLD_S, "frontal_deg": FRONTAL_DEG,
        "ruler": "scripts/f3_gap_cause.summarise (D199·D221과 같은 자)",
        "marks": {d: MARK[d] for d in ORDER},
        "v1": v1, "v2_cells7": v2_7, "v2_cells8": v2_8,
        "v1_run_offset": offset,
        "spearman": {"v1": sp_v1, "v2_cells7": sp_v2,
                     "v2_cells8": spearmans(v2_8),
                     "v2_cells7_outside_frontal": spearmans(
                         v2_7, direction_key="direction_correct_share_outside_frontal"),
                     "v1_defective_engineered_ttc": spearmans(v1_defect)},
        "verdict": verdict(sp_v1, sp_v2),
        "sensitivity": {
            "v1_defective_engineered_ttc": {d: v1_defect[d] for d in V1_DEFECT_RECORDS},
            "note": ("[확실] 민감도 셋: (1) v2를 8칸으로 세기 (2) 방향 정답률을 "
                     "정면 띠(|방위| < 5°) 밖에서만 세기 (3) v1의 ④·⑦을 **고치기 전 "
                     "결함 값**으로 두기 - (3)은 D315 결함 값이므로 판정에 쓰지 않는다"),
        },
        "note": ("[탐색] 새로 돌린 것이 없다 - 1차·2차 폐루프 기록을 다시 읽었다. "
                 "구간을 붙이지 않는다(D233 등록). v1과 v2는 제어기·칸 구성·공 수가 "
                 "모두 다르므로 두 Spearman의 차이는 '연관의 순위가 바뀌었다'까지만 "
                 "읽는다"),
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="D233 (ㄷ) 가설 지표 [탐색]")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)
    payload = build()
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                              encoding="utf-8")
    for label, table in (("v1", payload["v1"]), ("v2 (7칸 평균)", payload["v2_cells7"])):
        print(f"\n[{label}]  이른 경보 · 방향 정답 · 회피 (공 수)")
        for detector in ORDER:
            got = table[detector]
            print(f"  {MARK[detector]} {detector:<18}"
                  f"{got['lead_share_at_or_above']!s:>8}"
                  f"{got['direction_correct_share']!s:>8}"
                  f"{got['avoid_rate']!s:>8}   n={got['n_ball']}")
    for label, block in payload["spearman"].items():
        print(f"\n[Spearman · {label}]")
        for key, got in block.items():
            print(f"  {key:<42} {got['spearman']} (점 {got['n_points']})")
    print("\n[예측]", payload["verdict"]["prediction"])
    print("  성립:", payload["verdict"]["prediction_holds"])
    for key, got in payload["verdict"]["per_pair"].items():
        print(f"  {got['label']:<12} v1 {got['v1']} → v2 {got['v2']}"
              f" (|차| {got['abs_change']})")
    print(f"\n[적었다] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
