"""(c)2 **신호 바꿔치기** 비교 표와 판정 (D216, 학습 없음 · GPU 0).

통계는 D202를 그대로 쓴다 `[확실]`: 두 **실행**의 회피율 차이, **군집 = 환경 32**.
에피소드 짝은 폐루프에서 성립하지 않는다(감지기가 에피소드 길이를 바꾼다).
구간이 0을 빼고 **그리고** 차이가 **실행 간 퍼짐**(등록 보정에서 잰 0.0273,
D220)보다 클 때만 순서를 주장한다.

**가설 (D216이 결과 전에 커밋)** `[추정]`: **A ≈ ⑥** 이고 **B ≈ 섞기 GF** →
"배선의 이득은 주로 **좌우 분리(방향)**에서 온다". **C는 시점의 상한**을 준다.
어느 쪽이든 그대로 보고한다.

**정답을 쓴 팔은 성능이 아니다** `[확실]`: A는 방향을, C는 경보 시점을 정답에서
받는다. 이 숫자는 **대조군**이고 "이렇게 하면 더 잘 피한다"는 제안이 아니다.

    python scripts/f3_swap_table.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f3_spec_table as spec                   # noqa: E402

SWAP_DIR = PROJECT_ROOT / "reports" / "f3_swap"
SPEC_DIR = PROJECT_ROOT / "reports" / "f3_spec_coincide"
#: 등록 보정 묶음에서 **직접 잰** 실행 간 퍼짐 (D220)
SPREAD = 0.0273
GF = "circuit_gf"
SHUFFLED = "circuit_shuffled_gf_s3"
OUT = PROJECT_ROOT / "reports" / "f3_swap_table.json"
#: 팔마다 **무엇과 맞대는가** (D216의 가설이 가리키는 짝)
PAIRS = (("A_vs_gf", "A", GF, "A ≈ ⑥ 인가 (가설이 예측한 짝)"),
         ("A_vs_shuffled", "A", SHUFFLED, "A가 안쪽 판독(섞기 GF)보다 높은가"),
         ("B_vs_shuffled", "B", SHUFFLED, "B ≈ 섞기 GF 인가 (가설이 예측한 짝)"),
         ("B_vs_gf", "B", GF, "B가 ⑥보다 낮은가"),
         ("C_vs_gf", "C", GF, "시점을 정답으로 주면 얼마나 오르는가 (상한)"))


def hypothesis() -> dict:
    """D216이 **결과 전에** 커밋한 가설 문안. 바꿔 적지 않는다."""
    return {
        "mark": "[추정]",
        "registered": "D216 ((c)2, 실행 전 커밋)",
        "text": ("A ≈ ⑥ 이고 B ≈ 섞기 GF → 배선의 이득은 주로 "
                 "**좌우 분리(방향)**에서 온다. C는 시점의 상한을 준다"),
        "reporting": "어느 쪽이든 그대로 보고한다 - 가설이 틀리면 틀렸다고 적는다",
        "not_a_proposal": ("A는 방향을, C는 경보 시점을 **정답**에서 받는다 - "
                           "대조군이고 성능 제안이 아니다"),
    }


def compare(rows_a: Sequence[Mapping[str, Any]],
            rows_b: Sequence[Mapping[str, Any]], *, spread: float | None = SPREAD,
            iters: int = spec.BOOTSTRAP_ITERS,
            seed: int = spec.BOOTSTRAP_SEED) -> dict:
    """두 실행의 회피율 차이 (D202: 군집 = 환경). 값이 없으면 **적어 둔다**."""
    if not rows_a or not rows_b:
        return {"point": None, "ci95": None, "excludes_zero": None,
                "separable": None, "order_claimable": None,
                "verdict": "값이 없다",
                "reason": ("한쪽 실행의 기록이 없다 - 0으로 메우지 않는다 "
                           "(규칙 5)")}
    got = spec.run_diff_by_env(rows_a, rows_b, iters=iters, seed=seed,
                              run_to_run=spread)
    got.pop("per_env", None)
    claimable = bool(got.get("order_claimable"))
    got["verdict"] = (got.get("direction") if claimable else "구별되지 않는다")
    got["verdict_rule"] = ("구간이 0을 빼고 **그리고** 차이가 퍼짐보다 클 때만 "
                           f"순서를 주장한다 (퍼짐 {spread}, D202·D220)")
    return got


def judge(pairs: Mapping[str, Mapping[str, Any]]) -> dict:
    """가설 판정. 두 예측이 **다 맞아야** 지지다. 값이 없으면 판정하지 않는다."""
    a = pairs.get("A_vs_gf") or {}
    b = pairs.get("B_vs_shuffled") or {}

    def matches(got) -> bool | None:
        """'≈'는 **구별되지 않는다**는 뜻이다 (같다는 증거가 아니다)."""
        if got.get("verdict") == "값이 없다" or got.get("order_claimable") is None:
            return None
        return not bool(got.get("order_claimable"))

    a_ok, b_ok = matches(a), matches(b)
    holds = (None if a_ok is None or b_ok is None else bool(a_ok and b_ok))
    if holds is None:
        reading = "판정하지 않는다"
    elif holds:
        reading = ("A가 ⑥과 구별되지 않고 B가 섞기 GF와 구별되지 않는다 → 가설대로 "
                   "**배선의 이득은 주로 좌우 분리(방향)에서 온다**")
    else:
        parts = []
        if a_ok is False:
            parts.append(f"A가 ⑥과 구별된다({a.get('verdict')})")
        if b_ok is False:
            parts.append(f"B가 섞기 GF와 구별된다({b.get('verdict')})")
        reading = ("가설과 **어긋난다** - " + " · ".join(parts)
                   + ". 가설이 **틀렸다**고 적는다")
    return {
        "mark": "[추정] 가설 · [확실] 수치",
        "a_matches_gf": a_ok, "b_matches_shuffled": b_ok,
        "holds": holds, "reading": reading,
        "equivalence_limit": ("'≈'는 **구별되지 않는다**는 뜻이고 같다는 증거가 "
                              "아니다 - 동등성 검정을 한 것이 아니다"),
        "reason": ("비교할 값이 없다 - 판정하지 않는다 (규칙 5)"
                   if holds is None else "두 예측을 다 보았다"),
    }


def _records(path: Path) -> list[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))["rows"]
    except (OSError, ValueError, KeyError):
        return []


def _loop_row(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return next((r for r in payload.get("rows", [])
                 if r.get("signal") == "폐루프 (실제 감지기)"), None)


def build(*, swap_dir=SWAP_DIR, spec_dir=SPEC_DIR, spread: float | None = SPREAD,
          iters: int = spec.BOOTSTRAP_ITERS,
          seed: int = spec.BOOTSTRAP_SEED) -> dict:
    """팔 셋과 참고 둘을 모아 비교하고 판정한다."""
    from src.eval.f3_signal_swap import ARM_LABEL, ARM_TRUTH, ARMS

    arms, references = {}, {}
    for arm in ARMS:
        rows = _records(Path(swap_dir) / f"records_{arm}.json")
        summary = _loop_row(Path(swap_dir) / f"f3_swap_{arm}.json")
        arms[arm] = {
            "label": ARM_LABEL[arm], "truth_injected": ARM_TRUTH[arm],
            "status": ("측정" if summary else "실행이 없다"),
            "avoid_rate": (summary or {}).get("avoid_rate"),
            "ci95": (summary or {}).get("ci95"),
            "n_ball": (summary or {}).get("n_ball"),
            "false_alarm_rate_per_episode": (summary or {}).get(
                "false_alarm_rate_per_episode"),
            "swap": ((summary or {}).get("signal_report") or {}).get("swap"),
            "n_rows": len(rows)}
        arms[arm]["_rows"] = rows
    for name in (GF, SHUFFLED):
        summary = _loop_row(Path(spec_dir) / f"f3_spec_{name}.json")
        references[name] = {
            "status": ("측정" if summary else "실행이 없다"),
            "avoid_rate": (summary or {}).get("avoid_rate"),
            "ci95": (summary or {}).get("ci95"),
            "_rows": _records(Path(spec_dir) / f"records_{name}.json")}

    pairs = {}
    for key, arm, reference, question in PAIRS:
        pairs[key] = {
            "a": f"팔 {arm}", "b": reference, "question": question,
            **compare(arms.get(arm, {}).get("_rows") or [],
                      references.get(reference, {}).get("_rows") or [],
                      spread=spread, iters=iters, seed=seed)}

    for got in list(arms.values()) + list(references.values()):
        got.pop("_rows", None)
    return {
        "stage": "f3_swap_table", "registered": "D216 ((c)2)",
        "no_gpu": True, "swap_dir": str(swap_dir), "spec_dir": str(spec_dir),
        "calibration": ("등록 보정 (D206) - reports/f3_alarm_timing_coincide.json · "
                        "⑥ 임계 0.234718"),
        "run_to_run_spread": {"value": spread, "mark": "[확실]",
                              "source": "등록 보정 묶음에서 직접 쟀다 (D220)"},
        "hypothesis": hypothesis(),
        "arms": arms, "references": references, "pairs": pairs,
        "verdict": judge(pairs),
        "rule_3": ("정답 주입은 `src/eval/f3_signal_swap.py` 안에서만 했다 - "
                   "감지기 작업자는 프레임만 받는다 (CLAUDE.md 규칙 3)"),
        "note": ("[확실] 학습 없음 · 사람 규칙 · 팔마다 한 번. 통계는 D202(군집 = "
                 "환경 32)이고 1단계와 **같은 절차**다. test 분할은 열지 않았다"),
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="(c)2 바꿔치기 비교 표 (D216)")
    parser.add_argument("--swap-dir", dest="swap_dir", default=str(SWAP_DIR))
    parser.add_argument("--spec-dir", dest="spec_dir", default=str(SPEC_DIR))
    parser.add_argument("--spread", type=float, default=SPREAD)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    payload = build(swap_dir=Path(args.swap_dir), spec_dir=Path(args.spec_dir),
                    spread=args.spread)
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    print("팔:")
    for arm, got in sorted(payload["arms"].items()):
        print(f"  {arm}  회피 {got['avoid_rate']} {got['ci95'] or ''} "
              f"(공 {got['n_ball']}) · 정답 주입: {got['truth_injected']}")
    print("참고:")
    for name, got in payload["references"].items():
        print(f"  {name:<26} 회피 {got['avoid_rate']} {got['ci95'] or ''}")
    print("짝 비교:")
    for key, got in payload["pairs"].items():
        print(f"  {key:<16} {got['a']} − {got['b']:<26} "
              f"{got.get('point')} {got.get('ci95') or ''} "
              f"구별 {got.get('separable')} → {got['verdict']}")
    v = payload["verdict"]
    print(f"[판정] 가설 {v['holds']} - {v['reading']}")
    print(f"[swap-table] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
