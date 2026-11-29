#!/usr/bin/env python
"""주 결과표 - 등록 보정이 주 결과, 재촬영 전 보정을 나란히 (D214).

여기서 **숫자를 새로 만들지 않는다** `[확실]`: `f3_loop_table.py`가 만든 두 표
(`f3_loopc_table.json` = 등록 보정, `f3_loop_table.json` = 재촬영 전)를 읽어
나란히 놓고, ① 대비 회수율과 H2 재판정을 붙인다.

적는 것 (D214):
1. 입력별(②③④⑥⑦ × 시드 5) 폐루프 회피율과 구간 - 두 보정
2. 짝 비교 **여섯** (D196 등록 목록) - 두 보정
3. **① 대비 회수율** (X − ⑤) / (① − ⑤) (D94 · ⑤ 하한은 D99)
4. 다중 비교 `[탐색]` (D197) - 두 보정
5. H2(②−③) 재판정

회수율의 한계 `[확실]`: ①(정답 신호)과 ⑤는 카메라 경로를 쓰지 않아 **폐루프
값이 없다**. 그래서 폐루프 기준 회수율은 **정의되지 않는다** - `None`과 사유를
적고(규칙 5), 2단계 **대리 기준** 값을 **기준이 다른 값**으로 따로 적되
`[불확실]`로 표시하고 폐루프 숫자와 섞지 않는다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_ROOT / "reports"
#: 등록 보정으로 다시 돈 묶음 (D207) - **주 결과**
REGISTERED_TABLE = REPORTS / "f3_loopc_table.json"
#: 재촬영 전 보정 하의 결과 (D203) - 보존해 나란히 적는다
PRE_RESHOOT_TABLE = REPORTS / "f3_loop_table.json"
#: ① 상한과 ⑤ 하한이 있는 유일한 표 (대리 기준, D94 · D99)
STAGE2_TABLE = REPORTS / "f3_stage2_table.json"
OUT_PATH = REPORTS / "f3_main_table.json"

#: 등록된 보정 (D206) - 주 결과의 기준
REGISTERED_CALIBRATION = ("reports/f3_alarm_timing_coincide.json "
                          "(캡처 f3_capture_coincide, ⑥ 임계 0.234718)")
PRE_RESHOOT_CALIBRATION = ("reports/f3_alarm_timing.json "
                           "(재촬영 전 = 독립 결합 클립, ⑥ 임계 0.191896)")

#: H2를 묻는 짝: ② DN 패턴 대 ③ 섞은 회로 (같은 세포 수, 섞은 그래프)
H2_PAIR = ("surrogate_circuit_pattern", "surrogate_circuit_shuffled")
#: 2단계 표에서 ① 상한을 들고 있는 이름
ORACLE_SIGNAL = "oracle"

#: 시험이 등록 목록을 **베끼지 않도록** 여기서 가져간다 (규칙 2)
REGISTERED_PAIRS_FOR_TEST = (
    ("surrogate_circuit_gf", "surrogate_circuit_pattern", 0.1661),
    ("surrogate_circuit_gf", "surrogate_engineered", 0.1756),
    ("surrogate_circuit_gf", "surrogate_ttc_integrator", 0.2436),
    ("surrogate_circuit_pattern", "surrogate_circuit_shuffled", 0.0585),
    ("surrogate_circuit_pattern", "surrogate_ttc_integrator", 0.0775),
    ("surrogate_circuit_pattern", "surrogate_engineered", 0.0095),
)


def _load(path: Path | str) -> dict | None:
    """없으면 **멈추지 않고** None - 빈 칸은 0이 아니다 (규칙 5)."""
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _missing(path: Path | str) -> dict:
    return {"point": None, "ci95": None,
            "reason": f"표가 **없다**: {Path(path).name} (0으로 메우지 않는다)"}


def _side(table: dict | None, signal: str, path: Path | str) -> dict:
    if table is None:
        return _missing(path)
    got = (table.get("inputs") or {}).get(signal)
    if not got:
        return {"point": None, "ci95": None,
                "reason": f"그 표에 입력 {signal}이 **없다**"}
    cb = (got.get("closed_loop") or {}).get("cluster_bootstrap") or {}
    return {"point": cb.get("point"), "ci95": cb.get("ci95"),
            "n_seeds": cb.get("n_seeds"),
            "surrogate": ((got.get("surrogate") or {})
                          .get("cluster_bootstrap") or {}).get("point"),
            "gap": (got.get("gap") or {}).get("point"),
            "n_collapsed": (got.get("collapse") or {}).get("n_collapsed"),
            "frontal": ((got.get("frontal") or {})
                        .get("cluster_bootstrap") or {}).get("point"),
            "label": got.get("label"), "reason": None}


def _pair_side(table: dict | None, a: str, b: str, path: Path | str) -> dict:
    if table is None:
        return _missing(path)
    for p in table.get("pairs") or []:
        if (p.get("a"), p.get("b")) == (a, b):
            return {k: p.get(k) for k in (
                "point", "ci95", "excludes_zero", "order_claimable",
                "direction", "direction_phrase", "n_shared_seeds", "question",
                "label_a", "label_b")} | {"reason": None}
    return {"point": None, "ci95": None,
            "reason": f"그 표에 짝 {a} − {b}가 **없다**"}


def recovery_block(stage2: dict | None, *,
                   stage2_path: Path | str = STAGE2_TABLE) -> dict:
    """① 대비 회수율. 폐루프 기준은 **정의되지 않는다** (D214)."""
    closed = {
        "value": None, "values": {},
        "reason": ("**정의되지 않는다** `[확실]`: ①(정답 신호)과 ⑤(하한)은 "
                   "카메라 경로를 쓰지 않아 **폐루프 값이 없다** "
                   "(`f3_policy_loop.SIGNAL_TO_DETECTOR`에 없다). "
                   "분모 (① − ⑤)를 폐루프에서 만들 수 없으므로 0으로 "
                   "메우지 않고 비운다 (규칙 5)"),
    }
    #: 2단계 표는 입력을 `inputs`에 담는다 (`f3_stage2_table.py`)
    signals = (stage2 or {}).get("inputs") or {}
    oracle = ((signals.get(ORACLE_SIGNAL) or {})
              .get("cluster_bootstrap") or {}).get("point")
    floor = (stage2 or {}).get("floor") or {}
    values = {s: ((v.get("recovery_vs_oracle") or {}).get("value"))
              for s, v in signals.items() if s != ORACLE_SIGNAL}
    surrogate = {
        "mark": "[불확실]",
        "basis": "대리 신호 (2단계 표) - **폐루프와 기준이 다르다**",
        "formula": "(X − ⑤) / (① − ⑤), ⑤ 하한은 ⑤a·⑤b 중 높은 쪽 (D94 · D99)",
        "oracle_point": oracle,
        "floor": {"signal": floor.get("signal"), "label": floor.get("label"),
                  "rate": floor.get("rate")},
        "values": {} if stage2 is None else values,
        "source": str(stage2_path),
        "caveat": ("이 값을 폐루프 회피율과 **같은 표의 같은 줄로 읽지 말 것** - "
                   "대리는 감지기의 오차 모형이고 폐루프는 로봇의 반응을 "
                   "포함한다"),
        "reason": None if stage2 is not None else
        f"표가 **없다**: {Path(stage2_path).name}",
    }
    return {"registered": "D94 (회수율) · D99 (⑤ 하한) · D214 (한계 명시)",
            "closed_loop": closed, "surrogate": surrogate}


def _h2_one(pair: dict) -> dict:
    """등록 기준 그대로: 구간 0 미포함 + 방향 (D154 · D196)."""
    point, ci = pair.get("point"), pair.get("ci95")
    if point is None or not ci:
        return {"holds": None, "direction": None, "point": None, "ci95": None,
                "reason": pair.get("reason") or "값이 **없다**"}
    claimable = bool(pair.get("order_claimable"))
    direction = "② > ③" if point > 0 else "② < ③"
    if not claimable:
        return {"holds": None, "direction": None, "point": point, "ci95": ci,
                "reason": ("구간이 **0을 포함**한다 → 순서를 주장하지 않는다 "
                           "(미결)"),
                "direction_phrase": pair.get("direction_phrase")}
    return {"holds": point > 0, "direction": direction, "point": point,
            "ci95": ci,
            "reason": ("②가 ③보다 높고 구간이 0을 미포함 → **지지**" if point > 0
                       else "③이 ② 이상이고 구간이 0을 미포함 → **반증**"),
            "direction_phrase": pair.get("direction_phrase")}


def h2_block(registered: dict | None, pre: dict | None, *,
             registered_path: Path | str = REGISTERED_TABLE,
             pre_path: Path | str = PRE_RESHOOT_TABLE) -> dict:
    a, b = H2_PAIR
    reg = _h2_one(_pair_side(registered, a, b, registered_path))
    old = _h2_one(_pair_side(pre, a, b, pre_path))
    return {
        "hypothesis": ("H2 연결 구조 - 같은 세포 수에서 **배선 구조가 값을 "
                       "만드는가** (② DN 패턴 31세포 대 ③ 섞은 회로)"),
        "registered_criterion": ("D154 · D196의 짝 규칙: 짝 차이 구간이 0을 "
                                 "**미포함**하고 시드 방향이 일치하면 그 방향으로 "
                                 "주장한다. 0을 포함하면 **미결**"),
        "blind": False,
        "disclosure": ("`[확실]` 이 통계는 **D211에서 이미 봤다** - 가려 놓고 한 "
                       "사전 등록이 아니라 결과 전에 정해진 D154 · D196 기준의 "
                       "**적용**이다"),
        "basis": "폐루프 (학습된 정책), 군집 = 시드 5",
        **reg,
        "pre_reshoot": old,
        "same_as_pre_reshoot": (reg["holds"] == old["holds"]
                                if reg["holds"] is not None
                                and old["holds"] is not None else None),
    }


def build(*, registered: Path | str = REGISTERED_TABLE,
          pre_reshoot: Path | str = PRE_RESHOOT_TABLE,
          stage2: Path | str = STAGE2_TABLE) -> dict:
    reg_t, pre_t = _load(registered), _load(pre_reshoot)
    if reg_t is None:
        raise SystemExit(f"등록 보정 표가 없다: {registered}. "
                         "`f3_loop_table.py --prefix f3_loopc_`로 먼저 만든다")
    s2 = _load(stage2)

    signals = list((reg_t.get("inputs") or {}))
    inputs: dict[str, Any] = {}
    for s in signals:
        r = _side(reg_t, s, registered)
        p = _side(pre_t, s, pre_reshoot)
        inputs[s] = {"label": r.get("label") or s, "registered": r,
                     "pre_reshoot": p,
                     "delta": (None if r["point"] is None or p["point"] is None
                               else round(r["point"] - p["point"], 4))}

    pairs = []
    for p in reg_t.get("pairs") or []:
        a, b = p.get("a"), p.get("b")
        r = _pair_side(reg_t, a, b, registered)
        o = _pair_side(pre_t, a, b, pre_reshoot)
        pairs.append({
            "a": a, "b": b, "label_a": p.get("label_a"),
            "label_b": p.get("label_b"), "question": p.get("question"),
            "registered": r, "pre_reshoot": o,
            "direction_same": (None if not r.get("direction")
                               or not o.get("direction")
                               else r["direction"] == o["direction"]),
        })

    return {
        "stage": "f3_main_table",
        "registered": "D214 (사전 등록) · D196 · D178 · D192 5항 · D197",
        "basis": "폐루프 (학습된 정책) - 주 결과 (D154 조건 4)",
        "split": reg_t.get("split"),
        "calibration": {
            "main": "registered",
            "registered": REGISTERED_CALIBRATION,
            "pre_reshoot": PRE_RESHOOT_CALIBRATION,
            "why": ("등록 보정이 주 과제 결합(coincide)과 맞다 (D206). "
                    "재촬영 전 값은 지우지 않고 **나란히** 보존한다 (D121 · D203)"),
        },
        "n_runs": {"registered": reg_t.get("n_runs"),
                   "pre_reshoot": None if pre_t is None else pre_t.get("n_runs")},
        "inputs": inputs,
        "missing_inputs": reg_t.get("missing_inputs"),
        "pairs": pairs,
        "pair_rule": reg_t.get("pair_rule"),
        "recovery": recovery_block(s2, stage2_path=stage2),
        "multiplicity": {
            "registered": reg_t.get("multiplicity"),
            "pre_reshoot": None if pre_t is None else pre_t.get("multiplicity"),
        },
        "gap_verdict": {
            "registered": reg_t.get("gap_verdict"),
            "pre_reshoot": None if pre_t is None else pre_t.get("gap_verdict"),
        },
        "h2": h2_block(reg_t, pre_t, registered_path=registered,
                       pre_path=pre_reshoot),
        "note": ("[확실] 숫자를 새로 만들지 않았다 - 두 폐루프 표를 읽어 나란히 "
                 "놓았다. ①·⑤는 폐루프 값이 없으므로 회수율은 대리 기준으로만 "
                 "있고 기준이 다르다고 적었다 (D214)"),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.
                                     RawDescriptionHelpFormatter)
    parser.add_argument("--registered", default=str(REGISTERED_TABLE))
    parser.add_argument("--pre-reshoot", dest="pre_reshoot",
                        default=str(PRE_RESHOOT_TABLE))
    parser.add_argument("--stage2", default=str(STAGE2_TABLE))
    parser.add_argument("--out", default=str(OUT_PATH))
    args = parser.parse_args(argv)

    out = build(registered=args.registered, pre_reshoot=args.pre_reshoot,
                stage2=args.stage2)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False)
                              + "\n", encoding="utf-8")

    print(f"주 결과표 (주 결과 = 등록 보정) → {args.out}")
    print(f"{'입력':34s} {'등록':>18s} {'재촬영 전':>18s} {'차':>8s}")
    for s, got in out["inputs"].items():
        r, p = got["registered"], got["pre_reshoot"]
        rs = "없음" if r["point"] is None else f"{r['point']} {r['ci95']}"
        ps = "없음" if p["point"] is None else f"{p['point']} {p['ci95']}"
        print(f"  {got['label'][:30]:32s} {rs:>18s} {ps:>18s} "
              f"{'-' if got['delta'] is None else got['delta']:>8}")
    print("  짝 비교 (등록 / 재촬영 전):")
    for p in out["pairs"]:
        r, o = p["registered"], p["pre_reshoot"]
        print(f"    {p['label_a']} − {p['label_b']}: "
              f"{r['point']} {r['ci95']} → {r.get('direction') or '순서 주장 없음'}"
              f"  /  {o['point']} {o['ci95']} → "
              f"{o.get('direction') or '순서 주장 없음'}"
              f"{'' if p['direction_same'] is not False else '  **방향 다름**'}")
    rec = out["recovery"]
    print(f"  ① 대비 회수율: 폐루프 기준 = 없음 ({rec['closed_loop']['reason'][:40]}…)")
    print(f"    대리 기준 {rec['surrogate']['mark']} (① {rec['surrogate']['oracle_point']}): "
          + " · ".join(f"{k.replace('surrogate_','')} {v}"
                       for k, v in rec["surrogate"]["values"].items()))
    h2 = out["h2"]
    print(f"  H2 재판정: 성립 {h2['holds']} · {h2.get('direction')} "
          f"{h2['point']} {h2['ci95']} | 재촬영 전 성립 "
          f"{h2['pre_reshoot']['holds']} · {h2['pre_reshoot'].get('direction')} "
          f"→ 두 보정에서 같은가 {h2['same_as_pre_reshoot']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
