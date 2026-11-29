"""학습된 정책의 **폐루프 표** (D196 사전 등록 · D178 간격 · D112 · D160 비교).

여기 적는 값이 **주 결과**다 `[확실]`: 2단계의 대리 표(`f3_stage2_table.py`)는 학습
회가 남긴 대리 평가이고, D154 조건 4가 요구하는 것은 실제 카메라 → 인코더 → 감지기 →
해독기를 지난 폐루프다.

입력별로 적는 것:

1. **폐루프** 시드별 회피율 + 군집 부트스트랩(군집 = 시드) — 주 줄
2. **대리** 같은 값 — 비교용으로 나란히
3. **간격**(D178): 시드별 `대리 − 폐루프`의 **짝 차이**와 그 평균의 절댓값.
   0.05를 넘는 입력이 하나라도 있으면 `gap_verdict`가 멈추라고 적는다 —
   갱신 재학습은 **시작하지 않는다**(사용자 승인 사항).
4. **정면 띠(±5°)는 따로**(D112). 폐루프 보고서에는 방위별 칸이 없으므로 같은 회가
   남긴 **에피소드 기록**(`f3_loop_records_*.json`)에서 센다.
5. **붕괴**(2단계가 고른 체크포인트가 모방 초기화인 시드) — 분모에 남는다(규칙 5).

입력 간 비교는 2단계와 **같은 등록 통계**(시드별 짝 차이 + 군집 부트스트랩, D192의
사전 등록 5항)를 폐루프 값에 쓴다. 사람 규칙 폐루프(D160)는 **시드 1개**이므로
나란히 적기만 하고 구간 비교를 하지 않는다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from scripts import f3_multiplicity as mc
from scripts import f3_policy_loop as pl
from scripts import f3_seed_table as st
from scripts.f3_stage2_table import LABELS, PAIRS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS = PROJECT_ROOT / "reports"
OUT_PATH = REPORTS / "f3_loop_table.json"
#: 사람 규칙 폐루프의 출처 (관문 3차 = 대리 표와 D193이 쓴 그 실행)
RULE_GATE_PATH = REPORTS / "f3_rule_gate_record.json"
#: 폐루프로 돌 수 있는 입력 (①·⑤는 카메라 경로를 쓰지 않는다)
LOOP_INPUTS = tuple(sorted(pl.SIGNAL_TO_DETECTOR))
#: D196의 시드
LOOP_SEEDS = (20271101, 20261019, 20250615, 20240312, 20230907)
#: 정면 띠 (D112)
FRONTAL_DEG = 5.0


def load_reports(reports_dir: Path | str = REPORTS,
                 prefix: str = "f3_loop_") -> list[dict]:
    """`reports/f3_loop_<신호>_seed<시드>.json`에서 회마다 한 줄씩 읽는다.

    기록 파일(`f3_loop_records_*`)과 표 자신(`f3_loop_table.json`)은 회가 아니므로
    **읽지 않는다** `[확실]` — 회가 아닌 파일이 회 수에 들어가면 보고가 틀린다.
    """
    out = []
    for path in sorted(Path(reports_dir).glob(f"{prefix}*.json")):
        if path.name.endswith(".partial.json") or "_records_" in path.name:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("stage") != "f3_policy_loop":
            continue
        rows = payload.get("rows") or {}
        row: dict[str, Any] = {
            "signal": payload.get("signal"), "seed": payload.get("seed"),
            "detector": payload.get("detector"), "source": path.name,
            "selected_iteration": (payload.get("policy") or {}).get(
                "selected_iteration"),
            "collapsed": bool((payload.get("policy") or {}).get("collapsed")),
            "gap": payload.get("gap"),
            # 기록 파일 이름은 **머리에서** 만든다 (D207): 보정을 바꿔 다시 돈
            # 묶음은 다른 머리를 쓰므로 "f3_loop_"를 박아 두면 짝을 못 찾는다
            "records": str(Path(reports_dir)
                           / path.name.replace(prefix, prefix + "records_", 1)),
        }
        for which in ("closed_loop", "surrogate"):
            got = rows.get(which) or {}
            rate = got.get("avoid_rate")
            n_ball = got.get("n_ball")
            row[which] = ({} if rate is None or not n_ball else {
                "avoid_rate": float(rate), "n_ball": int(n_ball),
                "n_avoided": round(float(rate) * int(n_ball)),
                "ci95": got.get("ci95"),
                "false_alarm_rate_per_episode": got.get(
                    "false_alarm_rate_per_episode"),
                "n_null": got.get("n_null")})
        out.append(row)
    return out


def _rate_rows(rows: Sequence[Mapping[str, Any]], which: str) -> list[dict]:
    """군집 부트스트랩이 받는 모양으로 바꾼다 (값이 없는 시드는 빠진다)."""
    made = []
    for r in rows:
        got = r.get(which) or {}
        if not got:
            continue
        made.append({"seed": r.get("seed"), "avoid_rate": got["avoid_rate"],
                     "n_ball": got["n_ball"], "n_avoided": got["n_avoided"]})
    return made


def frontal_rows(rows: Sequence[Mapping[str, Any]], *,
                 frontal_deg: float = FRONTAL_DEG) -> list[dict]:
    """에피소드 기록에서 정면 띠(|방위| ≤ 5°)의 공만 센다 (D112).

    왜 기록에서 세나 `[확실]`: 폐루프 보고서는 방위별 칸을 남기지 않는다. 같은 회가
    남긴 기록에는 줄마다 `bearing_deg`가 있어서 띠를 뒤에서 셀 수 있다. 피함의 뜻은
    `aggregate`와 **같다**: 공이 있고 맞지 않은 에피소드다.
    """
    made = []
    for r in rows:
        path = Path(str(r.get("records") or ""))
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        band = [x for x in payload.get("rows") or []
                if x.get("has_ball") and x.get("bearing_deg") is not None
                and abs(float(x["bearing_deg"])) <= float(frontal_deg)]
        if not band:
            continue
        avoided = sum(1 for x in band if not x.get("hit"))
        made.append({"seed": r.get("seed"), "n_ball": len(band),
                     "n_avoided": avoided,
                     "avoid_rate": round(avoided / len(band), 4)})
    return made


def merge_records(rows: Sequence[Mapping[str, Any]]) -> dict:
    """회마다 따로 남은 폐루프 기록을 **한 파일로** 모은다 (D193 표의 입력).

    왜 모으나 `[확실]`: `f3_lead_table.py`는 `detector`로 줄을 고르므로 감지기별로
    시드 5개가 한 파일에 있어야 한 번에 표가 나온다. 줄마다 `signal`·`seed`를 적어
    어느 회에서 온 줄인지 **잃지 않는다**.

    한계 `[확실]`: 이렇게 모으면 선행 시간 분포가 **시드에 걸쳐 합동**이다 - 시드 간
    분산은 이 표에 들어오지 않는다(회피율 쪽은 군집 부트스트랩이 맡는다).
    """
    made: list[dict] = []
    sources = []
    for r in rows:
        path = Path(str(r.get("records") or ""))
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        got = payload.get("rows") or []
        for row in got:
            made.append({**row, "signal": r.get("signal"), "seed": r.get("seed")})
        sources.append({"file": path.name, "signal": r.get("signal"),
                        "seed": r.get("seed"), "n_rows": len(got)})
    return {"stage": "f3_closed_loop_records",
            "policy": "학습된 정책 (f3_policy_loop · D196)",
            "n_rows": len(made), "n_sources": len(sources),
            "sources": sources, "rows": made,
            "note": ("[확실] **학습된 정책 아래**의 폐루프 기록을 회마다 모았다. "
                     "조용한 에피소드도 줄로 남는다(규칙 5). 선행 시간 분포는 "
                     "시드에 걸쳐 **합동**이다")}


def gap_block(rows: Sequence[Mapping[str, Any]]) -> dict:
    """입력 하나의 간격 (D178). 짝 차이를 쓰고 **못 잰 시드를 메우지 않는다**."""
    closed = _rate_rows(rows, "closed_loop")
    surrogate = _rate_rows(rows, "surrogate")
    signed = st.paired_diff(surrogate, closed)
    per_seed = [{"seed": p["seed"], "gap": round(abs(p["diff"]), 4)}
                for p in signed["per_seed"]]
    point = None if signed["point"] is None else round(abs(signed["point"]), 4)
    return {"registered": ("D178: 입력별 |대리 − 폐루프|. 0.05 초과가 하나라도 "
                           "있으면 멈춘다"),
            "statistic": "시드별 짝 차이의 평균의 절댓값",
            "point": point,
            "per_seed": per_seed,
            "max_per_seed": (max((p["gap"] for p in per_seed), default=None)),
            "signed": signed,
            "n_seeds_without_gap": len([r for r in rows
                                        if not r.get("closed_loop")
                                        or not r.get("surrogate")]),
            "reason": (None if point is not None else
                       "대리·폐루프를 둘 다 가진 시드가 없다 - 0으로 메우지 않는다")}


def rule_gate_rows(path: Path | str = RULE_GATE_PATH, *,
                   policy_points: Mapping[str, float | None] | None = None) -> dict:
    """사람 규칙 폐루프(D160)를 학습된 정책 폐루프와 **나란히** 적는다."""
    path = Path(path)
    if not path.is_file():
        return {"rows": [], "source": str(path),
                "reason": f"사람 규칙 관문 기록이 없다: {path.name}",
                "caveat": None}
    payload = json.loads(path.read_text(encoding="utf-8"))
    by_detector = {}
    for row in payload.get("rows") or []:
        if str(row.get("signal", "")).startswith("폐루프"):
            by_detector[row.get("detector")] = row
    made = []
    for signal in LOOP_INPUTS:
        detector = pl.SIGNAL_TO_DETECTOR[signal]
        rule = by_detector.get(detector) or {}
        rule_rate = rule.get("avoid_rate")
        policy_rate = (policy_points or {}).get(signal)
        made.append({
            "signal": signal, "label": LABELS.get(signal, signal),
            "detector": detector,
            "rule_avoid_rate": rule_rate,
            "rule_ci95": rule.get("ci95"), "rule_n_ball": rule.get("n_ball"),
            "rule_false_alarm_rate_per_episode": rule.get(
                "false_alarm_rate_per_episode"),
            "policy_avoid_rate": policy_rate,
            "diff": (None if rule_rate is None or policy_rate is None
                     else round(float(policy_rate) - float(rule_rate), 4)),
        })
    return {"rows": made, "source": str(path),
            "seed": payload.get("seed"),
            "reason": None,
            "caveat": ("사람 규칙 폐루프는 **시드 1개**(20271101)다 - 나란히 적기만 "
                       "하고 구간 비교를 하지 않는다. 학습된 정책 쪽은 시드 5개의 "
                       "군집 부트스트랩 점추정이다")}


def build(reports_dir: Path | str = REPORTS, *,
          rule_gate: Path | str = RULE_GATE_PATH,
          prefix: str = "f3_loop_") -> dict:
    """폐루프 표 전체를 만든다."""
    rows = load_reports(reports_dir, prefix=prefix)
    by_signal: dict[str, list[dict]] = {}
    for row in rows:
        by_signal.setdefault(row["signal"], []).append(row)

    inputs: dict[str, Any] = {}
    gaps: dict[str, float | None] = {}
    for signal in LOOP_INPUTS:
        got = sorted(by_signal.get(signal, []), key=lambda r: r["seed"] or 0)
        if not got:
            continue
        closed = _rate_rows(got, "closed_loop")
        band = frontal_rows(got)
        gap = gap_block(got)
        gaps[signal] = gap["point"]
        inputs[signal] = {
            "label": LABELS.get(signal, signal),
            "detector": pl.SIGNAL_TO_DETECTOR[signal],
            "seeds": [{"seed": r["seed"],
                       "closed_loop_avoid_rate": (r.get("closed_loop") or {}
                                                  ).get("avoid_rate"),
                       "closed_loop_n_ball": (r.get("closed_loop") or {}
                                              ).get("n_ball"),
                       "surrogate_avoid_rate": (r.get("surrogate") or {}
                                                ).get("avoid_rate"),
                       "gap": r.get("gap"),
                       "selected_iteration": r.get("selected_iteration"),
                       "collapsed": r.get("collapsed"),
                       "false_alarm_rate_per_episode": (
                           r.get("closed_loop") or {}
                       ).get("false_alarm_rate_per_episode"),
                       "source": r.get("source")} for r in got],
            "missing_seeds": [s for s in LOOP_SEEDS
                              if s not in [r["seed"] for r in got]],
            "closed_loop": {"cluster_bootstrap": st.cluster_bootstrap(closed)},
            "surrogate": {"cluster_bootstrap": st.cluster_bootstrap(
                _rate_rows(got, "surrogate"))},
            "gap": gap,
            "collapse": st.collapse_rate([{"seed": r["seed"],
                                           "collapsed": r.get("collapsed")}
                                          for r in got]),
            "frontal": {"frontal_deg": FRONTAL_DEG,
                        "registered": "D112: 정면 띠(±5°)는 **따로** 적는다",
                        "source": "같은 회의 폐루프 에피소드 기록",
                        "cluster_bootstrap": st.cluster_bootstrap(band),
                        "per_seed": band,
                        "reason": (None if band else
                                   "폐루프 에피소드 기록이 없다 - 0으로 메우지 "
                                   "않는다")},
        }

    pairs = []
    for a, b, question in PAIRS:
        rows_a = _rate_rows(by_signal.get(a, []), "closed_loop")
        rows_b = _rate_rows(by_signal.get(b, []), "closed_loop")
        pairs.append({"a": a, "b": b, "label_a": LABELS.get(a, a),
                      "label_b": LABELS.get(b, b), "question": question,
                      "basis": "폐루프", **st.paired_diff(rows_a, rows_b)})

    points = {s: (v["closed_loop"]["cluster_bootstrap"] or {}).get("point")
              for s, v in inputs.items()}
    return {
        "stage": "f3_loop_table",
        "registered": "D196 (사전 등록) · D178 (간격) · D112 (정면 띠) · D192 5항",
        "basis": ("**폐루프가 주 결과**다 (D154 조건 4). 대리 값은 같은 회에서 같은 "
                  "정책으로 재서 나란히 적는다"),
        "split": "dev (규칙 11: test 분할은 열지 않았다)",
        #: 어느 묶음을 읽었는가 - 보정을 바꿔 다시 돈 회는 머리가 다르다 (D207)
        "prefix": prefix,
        "n_runs": len(rows),
        "inputs": inputs,
        "missing_inputs": [s for s in LOOP_INPUTS if s not in inputs],
        "gap_verdict": pl.gap_verdict(
            {s: gaps.get(s) for s in LOOP_INPUTS if s in inputs}),
        "pairs": pairs,
        # 다중 비교 보정은 **병기**다 (D197) - 위의 `pairs`가 등록 판정이다
        "multiplicity": mc.correct(pairs, basis="폐루프 (학습된 정책)"),
        "pair_rule": ("사전 등록 5항: 구간이 0을 **포함하지 않을 때만** 순서를 "
                      "주장한다. 입력별 구간은 기술용이다"),
        "rule_gate_comparison": rule_gate_rows(rule_gate, policy_points=points),
        "note": ("①·⑤는 카메라 경로를 쓰지 않으므로 폐루프 값이 없다 - ① 대비 "
                 "회수율은 폐루프에서 정의되지 않는다(2단계 대리 표에만 있다)"),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.
                                     RawDescriptionHelpFormatter)
    parser.add_argument("--reports", default=str(REPORTS))
    parser.add_argument("--prefix", default="f3_loop_",
                        help="회 파일 이름의 머리. 보정을 바꿔 다시 돈 묶음은 "
                             "다른 머리를 쓴다 (D207의 f3_loopc_). **표에도** "
                             "닿는다 - 머리를 고르면 그 묶음만 읽는다 (D210)")
    parser.add_argument("--rule-gate", dest="rule_gate",
                        default=str(RULE_GATE_PATH))
    parser.add_argument("--out", default=str(OUT_PATH))
    parser.add_argument("--merge-records-out", dest="merge_records_out",
                        default=None,
                        help="회별 폐루프 기록을 한 파일로 모아 쓴다 (D193 표의 입력)")
    args = parser.parse_args(argv)

    out = build(args.reports, rule_gate=args.rule_gate, prefix=args.prefix)
    if args.merge_records_out:
        merged = merge_records(load_reports(args.reports, prefix=args.prefix))
        Path(args.merge_records_out).write_text(
            json.dumps(merged, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8")
        print(f"기록 {merged['n_rows']}줄 ({merged['n_sources']}회) "
              f"→ {args.merge_records_out}")
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False)
                              + "\n", encoding="utf-8")
    print(f"{len(out['inputs'])} 입력 · {out['n_runs']} 회 → {args.out}")
    for signal, got in out["inputs"].items():
        cb = got["closed_loop"]["cluster_bootstrap"]
        gap = got["gap"]
        print(f"  {got['label']}: 폐루프 {cb['point']} {cb['ci95']} "
              f"(시드 {cb['n_seeds']}) · 간격 {gap['point']} "
              f"· 붕괴 {got['collapse']['n_collapsed']}/"
              f"{got['collapse']['n_seeds']}")
    verdict = out["gap_verdict"]
    print(f"  간격 판정 (D178, 기준 {verdict['threshold']}): "
          f"발동 {verdict['triggered']} · 초과 {verdict['over']}")
    print("  짝 비교 (폐루프):")
    for p in out["pairs"]:
        print(f"    {p['label_a']} − {p['label_b']}: {p['point']} "
              f"{p['ci95']} → {p['direction'] or '순서 주장 없음'}")
    rg = out["rule_gate_comparison"]
    if rg["rows"]:
        print("  사람 규칙 폐루프 대 학습된 정책 폐루프:")
        for r in rg["rows"]:
            print(f"    {r['label']}: 규칙 {r['rule_avoid_rate']} · "
                  f"정책 {r['policy_avoid_rate']} · 차 {r['diff']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
