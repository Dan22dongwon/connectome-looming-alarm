"""어느 실행이 **어느 경보 보정**을 썼는가 (D206, 측정만 · 학습 없음).

D203이 ⑥의 0.3822 → 0.5727을 **경보 보정 파일이 다른 것**으로 설명했다. 이
스크립트는 그 범위를 저장소 전체에서 **세어** 표로 만든다 - 어느 실행이 등록된
보정을 썼고 어느 실행이 아닌가.

두 보정 `[확실]`:

- `reports/f3_alarm_timing_coincide.json` - 캡처 `data/derived/f3_capture_coincide`
  (192편 · 매니페스트에 `coupling: coincide`·`lead_aim`). **D121이 등록한 재촬영**.
- `reports/f3_alarm_timing.json` - 캡처 `data/derived/f3_capture`
  (144편 · 매니페스트에 `coupling` 칸이 **없다**). **재촬영 전** 독립 결합 캡처.

보정이 간접으로 오는 경우도 따라간다 `[확실]`: GF 특이성은 판독마다 자기
해독기·임계값을 `reports/f3_gf_readouts.json`에서 받는데, 그 파일의 `capture_dir`가
어느 캡처인지가 그 실행의 보정을 정한다.

적합 불가·값 없음은 **0으로 메우지 않고** `불명`으로 센다(규칙 5).

    python scripts/f3_calibration_audit.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

REPORTS = PROJECT_ROOT / "reports"
OUT = REPORTS / "f3_calibration_audit.json"

#: 등록된 보정 (D111 주 과제 결합 = coincide · D121 재촬영)
REGISTERED_TIMING = "f3_alarm_timing_coincide.json"
REGISTERED_CAPTURE = "f3_capture_coincide"
#: 재촬영 **전** 보정 - 결과를 지우지 않고 `[탐색]`으로 보존한다 (D121)
PRE_RESHOOT_TIMING = "f3_alarm_timing.json"
PRE_RESHOOT_CAPTURE = "f3_capture"

#: 묶음 = (이름, 글로브 여럿, 설명). 글로브는 `reports/`에 상대 경로다.
GROUPS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("주 폐루프 25회", ("f3_loop_surrogate_*_seed*.json",),
     "D196 학습된 정책의 폐루프 평가 - D178 간격 판정의 자료"),
    ("GF 특이성 1단계", ("f3_spec/f3_spec_circuit_gf.json",
                         "f3_spec/f3_spec_circuit_dn_*.json",
                         "f3_spec/f3_spec_circuit_shuffled_gf*.json",
                         "f3_spec/f3_spec_circuit_pattern_hemi2.json"),
     "D200·D201 판독별 사람 규칙 폐루프"),
    ("D204 Q3 배선 대조", ("f3_spec/f3_spec_circuit_pattern_hemi2_s*.json",),
     "D204 섞기 실현 5개"),
    ("관문·대리 표", ("f3_rule_gate*.json",),
     "D160 관문과 그 녹화 - 2단계 학습이 베낀 대리 표의 출처"),
    ("D179 녹화", ("f3_record_surrogate_*.json",),
     "⑥·④ 같은 공 장면 녹화"),
)


def _basename(value: Any) -> str | None:
    return None if not isinstance(value, str) else Path(value).name


def capture_of_readout_report(path: Path) -> str | None:
    """적합 보고서가 **어느 캡처**로 보정했는가."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return _basename(payload.get("capture_dir"))


def calibration_sources(payload: Any) -> set[str]:
    """보고서 안에 적힌 보정 출처 파일 이름 전부."""
    found: set[str] = set()

    def walk(node: Any, depth: int = 0) -> None:
        if depth > 8:
            return
        if isinstance(node, dict):
            cal = node.get("calibration")
            if isinstance(cal, dict) and cal.get("source"):
                name = _basename(cal["source"])
                if name:
                    found.add(name)
            for value in node.values():
                walk(value, depth + 1)
        elif isinstance(node, list):
            for value in node[:64]:
                walk(value, depth + 1)

    walk(payload)
    return found


def classify(sources: set[str], *, readout_captures: dict[str, str | None]) -> str:
    """`등록` · `재촬영 전` · `섞임` · `불명` 중 하나."""
    marks = set()
    for name in sources:
        if name == REGISTERED_TIMING:
            marks.add("등록")
        elif name == PRE_RESHOOT_TIMING:
            marks.add("재촬영 전")
        elif name in readout_captures:
            capture = readout_captures[name]
            if capture == REGISTERED_CAPTURE:
                marks.add("등록")
            elif capture == PRE_RESHOOT_CAPTURE:
                marks.add("재촬영 전")
            else:
                marks.add("불명")
        else:
            marks.add("불명")
    if not marks:
        return "불명"
    if marks == {"등록"}:
        return "등록"
    if marks == {"재촬영 전"}:
        return "재촬영 전"
    return "섞임" if {"등록", "재촬영 전"} <= marks else "불명"


def threshold_table(*, reports=REPORTS) -> dict:
    """감지기별 **주 판독**(해독기 확률) 임계값을 두 보정에서 나란히."""
    def rows(name: str) -> dict[str, float]:
        try:
            payload = json.loads((reports / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {r["detector"]: r["threshold"] for r in payload.get("rows", [])
                if r.get("dataset") == "capture" and r.get("reading") == "해독기 확률"}

    pre, reg = rows(PRE_RESHOOT_TIMING), rows(REGISTERED_TIMING)
    out = []
    for detector in sorted(set(pre) | set(reg)):
        a, b = pre.get(detector), reg.get(detector)
        out.append({"detector": detector, "pre_reshoot": a, "registered": b,
                    "diff": (None if a is None or b is None else round(b - a, 6)),
                    "note": (None if a is not None else
                             "재촬영 전 보정에 **해독기 확률 줄이 없다** - 그 "
                             "실행은 퇴화한 `보정 임계`(1e-06)로 돌았다")})
    return {"reading": "해독기 확률 (D162의 주 판독)", "rows": out,
            "fa_ceiling": 0.2}


def build(*, reports=REPORTS) -> dict:
    readout_captures = {
        p.name: capture_of_readout_report(p)
        for p in (reports.glob("f3_gf_readouts*.json"))}

    groups = []
    for label, globs, why in GROUPS:
        files = sorted({p for pattern in globs for p in reports.glob(pattern)})
        entries = []
        for path in files:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                entries.append({"file": path.name, "verdict": "불명",
                                "sources": [], "reason": "읽을 수 없다"})
                continue
            sources = calibration_sources(payload)
            entries.append({
                "file": str(path.relative_to(reports)),
                "sources": sorted(sources),
                "verdict": classify(sources, readout_captures=readout_captures)})
        counts: dict[str, int] = {}
        for entry in entries:
            counts[entry["verdict"]] = counts.get(entry["verdict"], 0) + 1
        groups.append({"group": label, "why": why, "n_files": len(files),
                       "counts": counts, "files": entries})

    total: dict[str, int] = {}
    for group in groups:
        for key, value in group["counts"].items():
            total[key] = total.get(key, 0) + value
    return {
        "stage": "f3_calibration_audit", "registered_decision": "D206",
        "registered": {
            "timing": REGISTERED_TIMING, "capture": REGISTERED_CAPTURE,
            "why": ("D111이 주 과제 결합을 `coincide`로 고정했고(평가·학습 모두 "
                    "주 과제 정의를 쓴다) D121이 그 결합으로 캡처를 **다시 뜨도록** "
                    "등록했다 - 독립 결합 캡처 결과는 `[탐색]`으로 보존하라고 "
                    "적혀 있다. 매니페스트도 재촬영본에만 `coupling: coincide`가 "
                    "적혀 있다 `[확실]`")},
        "pre_reshoot": {"timing": PRE_RESHOOT_TIMING,
                        "capture": PRE_RESHOOT_CAPTURE,
                        "mark": "재촬영 전 보정 하의 결과 (D203·D206)"},
        "readout_reports": {k: v for k, v in readout_captures.items()},
        "totals": total, "groups": groups,
        "thresholds": threshold_table(reports=reports),
        "note": ("[확실] 측정만 - 아무것도 재실행하지 않았다. 판정은 보고서에 "
                 "적힌 보정 출처를 그대로 센 것이고, 간접 출처(판독 적합 보고서)는 "
                 "그 파일의 `capture_dir`로 따라갔다"),
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="경보 보정 계보 점검 (D206)")
    parser.add_argument("--reports", default=str(REPORTS))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    payload = build(reports=Path(args.reports))
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    print(f"등록 보정: {payload['registered']['timing']} "
          f"(캡처 {payload['registered']['capture']})")
    for group in payload["groups"]:
        print(f"  {group['group']:<20s} 파일 {group['n_files']:>3d} → "
              + " · ".join(f"{k} {v}" for k, v in sorted(group["counts"].items())))
    print(f"  합계: " + " · ".join(f"{k} {v}" for k, v in sorted(
        payload["totals"].items())))
    print("  임계값(해독기 확률):")
    for row in payload["thresholds"]["rows"]:
        print(f"    {row['detector']:<20s} 재촬영 전 {row['pre_reshoot']} → "
              f"등록 {row['registered']} (차 {row['diff']})")
    print(f"[calibration-audit] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
