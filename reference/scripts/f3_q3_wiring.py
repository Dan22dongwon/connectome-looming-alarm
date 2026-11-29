"""Q3 집단 판독의 **배선 대조** 판정 (D204, 학습 없음).

판정 기준은 **실행 전에** 등록했다 (D204):

> "진짜 hemi2가 섞기 hemi2 실현 **5개 전부**보다 높다" = 각 차이의 구간이 0을
> 빼고 **그리고** 차이의 크기가 **실행 간 퍼짐 0.0306**(D202)보다 클 때.

통계는 D202의 **두 실행 회피율 차이**(군집 = 환경 32)를 그대로 쓴다 - 에피소드
짝은 폐루프에서 성립하지 않는다. 적합할 수 없는 실현은 **결측으로 남긴다**
(0으로 메우지 않는다, 규칙 5).

1단계 표와 **따로 두는 이유** `[확실]`: 1단계는 D200·D201이 등록한 22개 판독으로
끝난 배치다. 같은 적합 보고서에 D204가 이름을 덧붙였으므로 1단계 표를 그대로
다시 모으면 판정 (나)의 분모가 바뀐다 - 그쪽은 `f3_spec_table.STAGE1_EXCLUDED`가
막고, 이 스크립트가 D204의 판정을 낸다.

보정 `[확실]`: 진짜와 섞기를 **같은 자**로 쟀다 - 둘 다 `f3_gf_readouts.json`의
해독기·임계값이고 그 보정은 `data/derived/f3_capture`(**D121 재촬영 전** 캡처
144편)에서 왔다. D203이 보고한 보정 불일치의 범위가 여기까지라는 뜻이고, 이
판정은 **그 보정 안에서** 일관된 비교다. 보정을 통일한 뒤의 재측정은 따로 등록한다.

    python scripts/f3_q3_wiring.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f3_readouts as ro                       # noqa: E402
from scripts import f3_spec_table as st                     # noqa: E402

REAL = ro.PATTERN_HEMI2
OUT = PROJECT_ROOT / "reports" / "f3_q3_wiring.json"


def _loop_row(path: Path) -> dict | None:
    """그 실행의 **폐루프 줄**. 파일이 없으면 `None`(0으로 메우지 않는다)."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return next((r for r in payload.get("rows", [])
                 if r.get("signal") == "폐루프 (실제 감지기)"), None)


def _records(path: Path) -> list[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))["rows"]
    except (OSError, ValueError, KeyError):
        return []


def verdict(entries: list[dict], *, spread: float | None) -> dict:
    """D204가 **실행 전에 커밋한** 판정. 값이 없으면 판정하지 않는다."""
    criterion = ("진짜 hemi2가 섞기 실현 **5개 전부**보다 높다 - 각 차이의 구간이 "
                 "0을 빼고 그리고 |차이| > 실행 간 퍼짐 (D204)")
    missing = [e["readout"] for e in entries if e.get("diff") is None
               or e["diff"].get("point") is None]
    higher = [e["readout"] for e in entries if e.get("diff")
              and e["diff"].get("point") is not None
              and float(e["diff"]["point"]) > 0.0
              and e["diff"].get("excludes_zero")
              and e["diff"].get("separable") is not False]
    not_higher = [e["readout"] for e in entries
                  if e["readout"] not in higher and e["readout"] not in missing]
    if not entries:
        holds: bool | None = None
        reason = "섞기 실현의 실행이 하나도 없다 - 판정하지 않는다"
    elif not_higher:
        holds, reason = False, f"진짜보다 낮다고 말할 수 없는 실현: {not_higher}"
    elif missing:
        holds = None
        reason = (f"실현 {len(missing)}개의 값이 없다 - 전부 조건이므로 판정 "
                  f"불가 (0으로 메우지 않는다, 규칙 5): {missing}")
    else:
        holds, reason = True, f"섞기 실현 {len(higher)}개 전부보다 높다"
    return {"registered": "D204 (실행 전 커밋)", "criterion": criterion,
            "n_realisations": len(entries), "n_higher": len(higher),
            "higher_than": higher, "not_higher": not_higher,
            "missing": missing, "run_to_run_spread": spread,
            "holds": holds, "reason": reason,
            "claim_if_holds": ("집단 판독(Q3)의 우위도 **배선에서 온다** - 판정 "
                               "(다)와 같은 꼴 (D204)")}


def build(*, spec_dir=st.SPEC_DIR, readout_report=st.READOUT_REPORT,
          iters: int = st.BOOTSTRAP_ITERS, seed: int = st.BOOTSTRAP_SEED,
          repeat_dir=st.REPEAT_DIR) -> dict:
    #: 보정을 바꿔 다시 돈 묶음은 **퍼짐도 그 묶음에서** 재야 한다 (D215)
    report = json.loads(Path(readout_report).read_text(encoding="utf-8"))
    fits = report["readouts"]
    spread = st.run_to_run_spread(spec_dir=spec_dir, repeat_dir=repeat_dir)
    real_rows = _records(Path(spec_dir) / f"records_{REAL}.json")
    real_row = _loop_row(Path(spec_dir) / f"f3_spec_{REAL}.json")

    entries, comparisons = [], []
    for name in ro.hemi2_shuffle_names():
        fit = fits.get(name) or {}
        rows = _records(Path(spec_dir) / f"records_{name}.json")
        row = _loop_row(Path(spec_dir) / f"f3_spec_{name}.json")
        entry: dict[str, Any] = {
            "readout": name, "shuffle_seed": (fit.get("spec") or {}).get(
                "shuffle_seed"),
            "graph": (fit.get("spec") or {}).get("graph"),
            "fit": {"alarm_status": fit.get("alarm_status"),
                    "dev_cv_alarm": ((fit.get("alarm") or {}).get(
                        "cross_validation") or {}).get("accuracy")},
            "capture": {k: (fit.get("capture") or {}).get(k)
                        for k in ("threshold", "alarm_rate",
                                  "false_alarm_rate")},
            "avoid_rate": (row or {}).get("avoid_rate"),
            "ci95": (row or {}).get("ci95"),
            "n_ball": (row or {}).get("n_ball"),
            "qualifies": (row or {}).get("qualifies"),
        }
        if row is None or not rows or not real_rows:
            entry.update({"diff": None,
                          "status": ("적합 불가 - " + str(fit.get("alarm_status"))
                                     if fit.get("alarm") is None
                                     else "폐루프 실행이 없다")})
            entries.append(entry)
            continue
        diff = st.run_diff_by_env(real_rows, rows, iters=iters, seed=seed,
                                  run_to_run=spread.get("spread_used"))
        entry["status"] = "측정"
        entry["diff"] = {k: v for k, v in diff.items() if k != "per_env"}
        comparisons.append({"a": REAL, "b": name, "question": "Q3",
                            "point": diff.get("point"), "ci95": diff.get("ci95"),
                            "excludes_zero": diff.get("excludes_zero"),
                            "diff_rows": diff.get("per_env")})
        entries.append(entry)

    return {
        "stage": "f3_q3_wiring", "registered": "D204 (실행 전 커밋)",
        "statistic": ("두 실행의 회피율 차이 (진짜 − 섞기), 군집 = 환경 "
                      "(D202). 에피소드 짝은 쓰지 않는다"),
        "real": {"readout": REAL,
                 "avoid_rate": (real_row or {}).get("avoid_rate"),
                 "ci95": (real_row or {}).get("ci95"),
                 "n_ball": (real_row or {}).get("n_ball"),
                 "capture_threshold": ((fits.get(REAL) or {}).get("capture")
                                       or {}).get("threshold")},
        "run_to_run": spread,
        "per_realisation": entries,
        "verdict": verdict(entries, spread=spread.get("spread_used")),
        "multiplicity": st.correct_env(comparisons, iters=iters, seed=seed),
        "calibration": {
            "mark": "[확실]",
            "source": str(readout_report),
            "capture_dir": report.get("capture_dir"),
            "note": ("진짜와 섞기를 **같은 자**로 쟀다. 그 자는 D121 **재촬영 전** "
                     "캡처(독립 결합 144편)에서 온 보정이다 - D203이 보고한 "
                     "불일치의 범위에 이 판정도 든다. 판정은 그 보정 **안에서** "
                     "일관되고, 보정을 통일한 뒤의 재측정은 따로 등록한다"),
        },
        "readout_report": str(readout_report), "spec_dir": str(spec_dir),
        "note": ("[확실] 학습 없음 - 사람 규칙을 판독마다 그대로 돌렸다. 실현마다 "
                 "**한 번** 돌았으므로 구간에 실행 간 분산은 없다 - 그래서 "
                 "`separable`로 퍼짐과 견준다. test 분할은 열지 않았다"),
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Q3 배선 대조 판정 (D204)")
    parser.add_argument("--spec-dir", dest="spec_dir", default=str(st.SPEC_DIR))
    parser.add_argument("--readout-report", dest="readout_report",
                        default=str(st.READOUT_REPORT))
    parser.add_argument("--repeat-dir", dest="repeat_dir",
                        default=str(st.REPEAT_DIR))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    payload = build(spec_dir=Path(args.spec_dir),
                    readout_report=Path(args.readout_report),
                    repeat_dir=Path(args.repeat_dir))
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    real = payload["real"]
    print(f"진짜 {real['readout']} 회피 {real['avoid_rate']} {real['ci95']} "
          f"(공 {real['n_ball']})")
    for e in payload["per_realisation"]:
        d = e.get("diff") or {}
        print(f"  {e['readout']:<26s} 회피 {e['avoid_rate']} {e['ci95'] or ''} "
              f"| 진짜−섞기 {d.get('point')} {d.get('ci95') or ''} "
              f"{d.get('direction_phrase') or ''} "
              f"구별 {d.get('separable')}" if e["status"] == "측정"
              else f"  {e['readout']:<26s} {e['status']}")
    v = payload["verdict"]
    print(f"[판정] 배선(Q3) {v['holds']} - {v['reason']} "
          f"(퍼짐 {v['run_to_run_spread']})")
    print(f"[q3-wiring] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
