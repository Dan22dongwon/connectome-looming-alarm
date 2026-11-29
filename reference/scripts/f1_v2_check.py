"""v2 합격 판정 — 측정 보고를 모아 **판정만** 한다 (D235 기준 ①~⑤ · D241).

시뮬레이터를 불러오지 않는다. 읽는 것은 제어기 평가(`f1_controller_eval.py`)와 T05
(`p1_env_check.py --stage stand`)의 보고뿐이다.

기준선을 **파일에서 읽는다** `[확실]`: 기준 ②의 비교 기준은 "같은 정의로 다시 잰 v1 값"
(D236 ③)이고 기준 ③의 머리 흔들림 기준도 v1 측정값이다 - 0.4333이나 1.067을 코드에
박으면 기준선이 바뀌어도 모른다. 둘 다 `reports/f1_controller_eval_v1.json`에서 읽는다.

    python scripts/f1_v2_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f1_logic as f1            # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
#: 기준 ①은 **두 물리 스텝 양쪽**에서 종료 0건이어야 한다 (D79와 같은 기준)
T05_STEPS = ("0.005", "0.00125")


def _read(path: Path):
    """없는 파일은 `None`이다 - 0으로 메우지 않는다 (규칙 5)."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def v1_baseline(reports_dir: Path = REPORTS) -> dict:
    """기준 ②의 비교 기준과 기준 ③의 머리 흔들림 기준값 (v1 측정 파일에서)."""
    payload = _read(reports_dir / "f1_controller_eval_v1.json")
    if payload is None:
        raise SystemExit("v1 기준선이 없다 - scripts/f1_controller_eval.py --label v1을 "
                         "먼저 돌려야 한다 (D236 ③)")
    measurements = payload["summary"]["measurements"]
    return {
        "clear_s": (measurements.get("clear_time_s") or {}).get("mean"),
        "head_shake_rms": (measurements.get("standing") or {}).get("head_shake_rms"),
        "deployed_command": measurements.get("deployed_command"),
        "source": "reports/f1_controller_eval_v1.json",
    }


def verdict_fn(label: str):
    """그 표를 **몇 기준으로** 볼지 고른다. v1·v2는 다섯, 그 뒤는 **여섯**이다.

    처음에는 `label.startswith("v3")`로 썼는데 그러면 v4·v5가 모두 v2의 다섯 기준으로
    떨어진다 - 실제로 v4 판정이 ⑥ 자세 없이 나왔다(2026-10-28). 등록(D245·D247)은
    "기준 ①~⑥"이므로 **새 판은 여섯이 기본**이고 v1·v2만 예외로 둔다.
    """
    return (f1.v2_verdict if label.startswith(("v1", "v2")) else f1.v3_verdict)


def judge(label: str, *, reports_dir: Path = REPORTS, exploratory: bool = False) -> dict:
    """한 제어기(= 한 시드)의 측정을 모아 기준 다섯으로 판정한다."""
    base = v1_baseline(reports_dir)
    payload = _read(reports_dir / f"f1_controller_eval_{label}.json")
    if payload is None:
        return {"label": label, "exploratory": exploratory, "measurements": None,
                "verdict": {"criteria": {}, "passed": False},
                "reason": f"평가 보고가 없다: f1_controller_eval_{label}.json"}
    measurements = dict(payload["summary"]["measurements"])
    t05 = {}
    for dt in T05_STEPS:
        report = _read(reports_dir / f"f1_v2_t05_{label}_{dt}.json")
        t05[dt] = (None if report is None
                   else int(report["verdict"]["n_terminated"]))
    measurements["t05_terminations"] = t05
    standing = dict(measurements.get("standing") or {})
    standing["head_shake_rms_v1"] = base["head_shake_rms"]
    measurements["standing"] = standing
    verdict = verdict_fn(label)(measurements, baseline_clear_s=base["clear_s"])
    return {
        "label": label, "exploratory": exploratory,
        "measurements": measurements, "verdict": verdict,
        "baseline_clear_s": base["clear_s"],
        "baseline_source": base["source"],
        "deployed_command": measurements.get("deployed_command"),
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="v2 합격 판정 (D235 기준 ①~⑤)")
    parser.add_argument("--labels", default=None,
                        help="기본은 등록된 3시드 + 탐색 1시드")
    parser.add_argument("--out", default=str(REPORTS / "f1_v2_verdict.json"))
    args = parser.parse_args(argv)

    if args.labels:
        labels = [(name, name.endswith("_explore")) for name in args.labels.split(",")]
    else:
        labels = [(f"v2_seed{seed}", False) for seed in f1.V2_SEEDS]
        labels.append((f"v2_seed{f1.V2_SEEDS[0]}_explore", True))

    rows = [judge(label, exploratory=explore) for label, explore in labels]
    choice = f1.pick_v2_seed([
        {"seed": r["label"], "passed": r["verdict"]["passed"],
         "exploratory": r["exploratory"],
         "clear_time_s": (r["measurements"] or {}).get("clear_time_s") or {"mean": None}}
        for r in rows if (r["measurements"] or {}).get("clear_time_s")
    ])
    payload = {
        "stage": "f1_v2_verdict",
        "criteria_source": "docs/decisions.md D235 (기준 ①~⑤) · D236 ② · D239 · D241",
        "baseline": v1_baseline(),
        "rows": rows,
        "choice": choice,
        "note": ("[확실] 하나도 통과하지 못하면 기준을 낮추지 않고 v1을 쓴다 (D235). "
                 "탐색 시드(±3.0)는 값은 적지만 선택 대상이 아니다 (D236 ①)"),
    }
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    for row in rows:
        mark = "탐색 " if row["exploratory"] else ""
        criteria = row["verdict"].get("criteria") or {}
        state = {"True": "통과", "False": "미달", "None": "판정불가"}
        summary = " · ".join(f"{name}={state[str(value)]}"
                             for name, value in criteria.items())
        print(f"  {mark}{row['label']:<26s} {summary or row.get('reason', '')}")
    print(f"\n고른 시드: {choice['chosen_seed']} "
          f"(v1로 되돌림: {choice['fallback_to_v1']}) -> {args.out}")
    return 0 if choice["chosen_seed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
