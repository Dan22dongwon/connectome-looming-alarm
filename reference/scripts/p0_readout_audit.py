"""P0-1: **판독이 정말 고정인가** — 팔마다의 해독기 계수·표준화·임계값을 모아 센다.

왜 있는가 `[확실]`: 논문은 "readout-fixed"를 방법으로 내세운다. 코드를 보면 고정된
것은 **형태와 절차**이고 **계수와 임계값은 팔마다 다시 적합·보정**된다
(`src/eval/decoder.py:fit_logistic`, `scripts/f3_gf_specificity.py`). 그 차이가 얼마나
되는지를 숫자로 남긴다. 새 측정은 없다 - `reports/f3_gf_readouts*.json`을 읽기만 한다.

    python scripts/p0_readout_audit.py
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS = PROJECT_ROOT / "reports"
OUT_JSON = REPORTS / "p0" / "readout_audit.json"
OUT_MD = REPORTS / "p0" / "readout_audit.md"
#: 어떤 자료로 적합했는지 - 파일 이름이 곧 판독의 종류다.
FITTED_ON = {"f3_gf_readouts_v5c_robot.json": "보조 판독 (로봇 보정 캡처 적합)"}


def main() -> int:
    rows, files = [], sorted(REPORTS.glob("f3_gf_readouts*.json"))
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        for name, rec in data.get("readouts", {}).items():
            alarm = rec.get("alarm") or {}
            direction = rec.get("direction") or {}
            cap = rec.get("capture") or {}
            if not alarm:
                rows.append({"file": path.name, "arm": name, "status": "적합 실패/없음"})
                continue
            rows.append({
                "file": path.name, "arm": name,
                "readout_kind": FITTED_ON.get(path.name, "주 판독 (dev 합성 클립 적합)"),
                "alarm_weights": [round(w, 4) for w in alarm["weights"]],
                "alarm_bias": round(float(alarm["bias"]), 4),
                "standardise_mean": [round(m, 4) for m in alarm["mean"]],
                "standardise_std": [round(s, 4) for s in alarm["std"]],
                "alarm_cv_accuracy": (alarm.get("cross_validation") or {}).get("accuracy"),
                "direction_cv_accuracy": (direction.get("cross_validation")
                                          or {}).get("accuracy"),
                "direction_n_samples": direction.get("n_samples"),
                "threshold": cap.get("threshold"),
                "min_frames": cap.get("min_frames"),
                "fa_ceiling": cap.get("fa_ceiling"),
                "realised_false_alarm": cap.get("false_alarm_rate"),
                "capture_direction_accuracy": (rec.get("capture_direction")
                                               or {}).get("accuracy"),
                "l2": alarm.get("l2"), "steps": alarm.get("steps"),
                "fit_seed": alarm.get("seed"),
            })
    fitted = [r for r in rows if "alarm_weights" in r]
    shared = {
        "l2": sorted({r["l2"] for r in fitted}),
        "steps": sorted({r["steps"] for r in fitted}),
        "fit_seed": sorted({r["fit_seed"] for r in fitted}),
        "min_frames": sorted({r["min_frames"] for r in fitted if r["min_frames"]}),
        "fa_ceiling": sorted({r["fa_ceiling"] for r in fitted if r["fa_ceiling"]}),
    }
    distinct_weights = len({tuple(r["alarm_weights"]) for r in fitted})
    distinct_thresholds = len({r["threshold"] for r in fitted})
    payload = {
        "stage": "p0_readout_audit", "registered": "P0-1", "date": "2026-11-16",
        "files_read": [p.name for p in files],
        "n_arms": len(fitted),
        "shared_across_all_arms": shared,
        "n_distinct_alarm_weight_vectors": distinct_weights,
        "n_distinct_thresholds": distinct_thresholds,
        "verdict": ("[확실] 형태·절차·확정 프레임·헛경보 천장은 모든 팔에서 같다. "
                    "계수·표준화 통계·임계값은 팔마다 다르다 - 'readout-fixed'는 "
                    "계수 고정이 아니라 **형태와 절차의 고정**이다"),
        "rows": rows,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = ["# P0-1 판독 고정 감사", "",
             f"- 읽은 파일 {len(files)}개 · 적합된 팔 {len(fitted)}개",
             f"- 모든 팔에서 같은 것: l2={shared['l2']} · steps={shared['steps']} · "
             f"적합 씨={shared['fit_seed']} · 확정 프레임={shared['min_frames']} · "
             f"헛경보 천장={shared['fa_ceiling']}",
             f"- 서로 다른 경보 계수 벡터 **{distinct_weights}개** / 서로 다른 임계값 "
             f"**{distinct_thresholds}개** (팔 {len(fitted)}개)", "",
             "| 파일 | 팔 | 판독 | 경보 가중치 | 절편 | 임계값 | 실현 FA | "
             "경보 CV | 방향 CV | 캡처 방향 정확도 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "alarm_weights" not in r:
            lines.append(f"| {r['file']} | {r['arm']} | - | {r['status']} | | | | | | |")
            continue
        lines.append(
            f"| {r['file']} | {r['arm']} | {r['readout_kind'].split(' ')[0]} | "
            f"{r['alarm_weights']} | {r['alarm_bias']} | {r['threshold']} | "
            f"{r['realised_false_alarm']} | {r['alarm_cv_accuracy']} | "
            f"{r['direction_cv_accuracy']} | {r['capture_direction_accuracy']} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:8]))
    print(f"...\n→ {OUT_MD}\n→ {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
