"""D378 (D379 등록): ⑥의 임계만 **FA ≤ 0.03**으로 바꾼 경보 보정 파일을 만든다.

왜 한 줄만 고치는가 `[확실]`: ④는 임계를 **바닥까지 내려도 캡처 헛경보가 0.000**이라
맞출 수 있는 쪽이 ⑥ 하나다(D379). FA 천장을 0.03으로 바꿔 **다시 보정하면 ④의 임계도
같이 바뀌므로**(가장 낮은 임계 규칙), 등록대로 **④는 그대로 두고 ⑥ 줄만 바꾼다**.

- 바탕: `reports/f3_alarm_timing_v5c_pooled_fa010.json` (실험 C가 쓴 그 파일)
- ⑥의 새 임계: `--sweep`이 가리키는 FA ≤ 0.03 보정 결과
- **한 줄 말고는 바뀌지 않았음을 검사한다** (바뀌면 멈춘다)
- **멈춤 조건**: 새 임계에서 ⑥의 캡처 경보율이 `--min-alarm-rate`(0.50) 미만이면
  `proceed: false`를 적고 **0이 아닌 코드로 끝난다** - 체인이 폐루프를 건너뛴다

    python scripts/d378_threshold.py --sweep reports/f3_alarm_timing_d378_fa003.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

REPORTS = PROJECT_ROOT / "reports"
BASE = REPORTS / "f3_alarm_timing_v5c_pooled_fa010.json"
READING = "해독기 확률"
DETECTOR = "circuit_gf"


def pick(rows, detector: str, dataset: str = "capture", reading: str = READING) -> dict:
    got = [r for r in rows if r.get("detector") == detector
           and r.get("dataset") == dataset and r.get("reading") == reading]
    if len(got) != 1:
        raise SystemExit(f"{detector}/{dataset}/{reading} 줄이 {len(got)}개다 (1개여야 한다)")
    return got[0]


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="D378 ⑥ 임계 교체")
    parser.add_argument("--sweep", required=True, help="FA<=0.03 보정 결과")
    parser.add_argument("--base", default=str(BASE))
    parser.add_argument("--min-alarm-rate", dest="min_alarm", type=float, default=0.50)
    parser.add_argument("--fa-target", dest="fa_target", type=float, default=0.03)
    parser.add_argument("--out", default=str(REPORTS / "f3_alarm_timing_d378.json"))
    parser.add_argument("--record", default=str(REPORTS / "f3_d378_threshold.json"))
    args = parser.parse_args(argv)

    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    sweep = json.loads(Path(args.sweep).read_text(encoding="utf-8"))
    old = pick(base["rows"], DETECTOR)
    new = pick(sweep["rows"], DETECTOR)
    old_eng = pick(base["rows"], "engineered")

    fa = float(new.get("false_alarm_rate"))
    alarm = float(new.get("alarm_rate"))
    proceed = fa <= float(args.fa_target) + 1e-12 and alarm >= float(args.min_alarm)
    record = {
        "stage": "f3_d378_threshold", "registered": "D378 · D379",
        "rule": "[확실] 보정 캡처에서 실현 FA <= 0.03이 되는 **가장 낮은 ⑥ 임계** + "
                "확정 프레임 2. ④는 임계·설정 그대로 둔다 (④는 바닥 임계에서도 "
                "캡처 헛경보가 0.000이라 맞출 수 없다)",
        "fa_target": float(args.fa_target), "min_alarm_rate": float(args.min_alarm),
        "circuit_gf": {
            "threshold_before": old.get("threshold"),
            "false_alarm_before": old.get("false_alarm_rate"),
            "alarm_rate_before": old.get("alarm_rate"),
            "lead_fraction_ge_needed_before": (old.get("lead_s") or {}).get("fraction_ge_needed"),
            "threshold_after": new.get("threshold"),
            "false_alarm_after": fa, "alarm_rate_after": alarm,
            "lead_fraction_ge_needed_after": (new.get("lead_s") or {}).get("fraction_ge_needed"),
            "min_frames": new.get("min_frames"),
        },
        "engineered": {"threshold": old_eng.get("threshold"),
                       "false_alarm_rate": old_eng.get("false_alarm_rate"),
                       "changed": False},
        "gap_before": round(abs(float(old.get("false_alarm_rate") or 0.0)
                                - float(old_eng.get("false_alarm_rate") or 0.0)), 4),
        "gap_after": round(abs(fa - float(old_eng.get("false_alarm_rate") or 0.0)), 4),
        "proceed": bool(proceed),
        "stop_reason": (None if proceed else
                        ("실현 FA가 목표를 넘는다" if fa > float(args.fa_target)
                         else f"캡처 경보율 {alarm} < {args.min_alarm} - 신호가 "
                              f"사실상 꺼졌다. 폐루프를 돌리지 않는다 (D378 멈춤 조건)")),
    }
    Path(args.record).write_text(json.dumps(record, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
    print(json.dumps(record["circuit_gf"], ensure_ascii=False))
    print(f"헛경보 차: {record['gap_before']} → {record['gap_after']} · "
          f"진행 {record['proceed']}")
    if not proceed:
        print(f"멈춤: {record['stop_reason']}")
        return 2

    merged = json.loads(json.dumps(base))
    changed = 0
    for row in merged["rows"]:
        if (row.get("detector") == DETECTOR and row.get("dataset") == "capture"
                and row.get("reading") == READING):
            for key in ("threshold", "false_alarm_rate", "alarm_rate", "lead_s",
                        "lead_median_plus_one_frame", "ceiling_s", "min_frames"):
                if key in new:
                    row[key] = new[key]
            row["threshold_source"] = "D378: FA <= 0.03에서 다시 보정 (⑥만)"
            changed += 1
    if changed != 1:
        raise SystemExit(f"⑥ 줄을 {changed}개 고쳤다 - 1개여야 한다 (D378)")
    # ④를 포함한 다른 줄이 그대로인지 **검사한다**
    for row_new, row_old in zip(merged["rows"], base["rows"]):
        same_row = (row_new.get("detector") == DETECTOR
                    and row_new.get("dataset") == "capture"
                    and row_new.get("reading") == READING)
        if not same_row and row_new != row_old:
            raise SystemExit(f"⑥ 밖의 줄이 바뀌었다: {row_new.get('detector')} "
                             f"{row_new.get('dataset')} {row_new.get('reading')}")
    merged["stage"] = "f3_alarm_timing_d378"
    merged["d378_note"] = ("[확실] ⑥의 capture·해독기 확률 줄만 FA <= 0.03 보정으로 "
                           "바꿨다. ④를 포함한 나머지 줄은 바탕 파일과 **같다**(검사함)")
    Path(args.out).write_text(json.dumps(merged, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(f"→ {args.out} (고친 줄 {changed}개)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
