""""결론이 보정을 바꿔도 같은가" (D208, `[탐색]` · 학습 없음).

1단계와 D204는 **재촬영 전** 보정으로 쟀고(D206) 그 안에서는 서로 같은 자다. 이
스크립트는 같은 비교를 **등록 보정**(coincide)에서 다시 해, D208이 등록한 비교
단위마다 **부호와 구별 가능성**이 같은지 적는다:

- (ㄱ) ⑥ > 섞기 GF 실현 (판정 (다)의 가장 얇은 자리)
- (ㄴ) Q3 > 섞기 hemi2 실현 (D204)
- (ㄷ) Q3 대 ⑥ (1단계의 "(나)로 설명되지 않는 결과")
- (ㄹ) 좁은 판독(DNp11·DNp04)이 ⑥ 구간과 **겹치는가** (판정 (나))

할 수 없는 것을 그대로 적는다 `[확실]`: (가)와 (나)의 **분모 전체**는 8개로 다시
잴 수 없다 - 이것은 민감도이고 **1단계 판정을 대체하지 않는다**(D208).

퍼짐 `[추정]`: 실행 간 퍼짐 0.0306은 **재촬영 전** 묶음에서 쟀다(판독 7개를 두
번, D202). 등록 보정 묶음에는 반복 측정이 없어 같은 값을 **옮겨 쓴다** - 그 가정을
보고서에 적는다.

    python scripts/f3_calibration_sensitivity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f3_spec_table as st                     # noqa: E402

PRE_DIR = PROJECT_ROOT / "reports" / "f3_spec"
POST_DIR = PROJECT_ROOT / "reports" / "f3_spec_coincide"
OUT = PROJECT_ROOT / "reports" / "f3_calibration_sensitivity.json"

GF = "circuit_gf"
Q3 = "circuit_pattern_hemi2"
#: D208이 **결과 보기 전에** 고른 비교 단위
UNITS: tuple[tuple[str, str, str, str], ...] = (
    ("ㄱ", GF, "circuit_shuffled_gf_s3", "판정 (다) - ⑥ > 섞기 GF (1단계 최저)"),
    ("ㄱ", GF, "circuit_shuffled_gf_s5", "판정 (다) - ⑥ > 섞기 GF (1단계 최고)"),
    ("ㄴ", Q3, "circuit_pattern_hemi2_s2", "D204 - Q3 > 섞기 hemi2 (최저)"),
    ("ㄴ", Q3, "circuit_pattern_hemi2_s3", "D204 - Q3 > 섞기 hemi2 (최고)"),
    ("ㄷ", Q3, GF, "1단계의 '(나)로 설명되지 않는 결과' - Q3 대 ⑥"),
    ("ㄹ", GF, "circuit_dn_DNp11", "판정 (나) - 좁은 판독이 ⑥과 겹치는가"),
    ("ㄹ", GF, "circuit_dn_DNp04", "판정 (나) - 좁은 판독이 ⑥과 겹치는가"),
)


def _records(spec_dir: Path, name: str) -> list[dict]:
    path = spec_dir / f"records_{name}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))["rows"]
    except (OSError, ValueError, KeyError):
        return []


def _loop_row(spec_dir: Path, name: str) -> dict | None:
    path = spec_dir / f"f3_spec_{name}.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return next((r for r in payload.get("rows", [])
                 if r.get("signal") == "폐루프 (실제 감지기)"), None)


def one_side(spec_dir: Path, a: str, b: str, *, spread: float | None,
             iters: int, seed: int) -> dict:
    """한 보정에서 (a − b) 차이와 두 회피율. 값이 없으면 `None`을 적는다."""
    rows_a, rows_b = _records(spec_dir, a), _records(spec_dir, b)
    row_a, row_b = _loop_row(spec_dir, a), _loop_row(spec_dir, b)
    out: dict[str, Any] = {
        "dir": str(spec_dir),
        "a": {"readout": a, "avoid_rate": (row_a or {}).get("avoid_rate"),
              "ci95": (row_a or {}).get("ci95")},
        "b": {"readout": b, "avoid_rate": (row_b or {}).get("avoid_rate"),
              "ci95": (row_b or {}).get("ci95")},
    }
    if not rows_a or not rows_b:
        out.update({"diff": None, "overlaps": None,
                    "status": "실행이 없다 - 0으로 메우지 않는다"})
        return out
    diff = st.run_diff_by_env(rows_a, rows_b, iters=iters, seed=seed,
                              run_to_run=spread)
    out["status"] = "측정"
    out["diff"] = {k: v for k, v in diff.items() if k != "per_env"}
    if out["a"]["ci95"] and out["b"]["ci95"]:
        from scripts.f3_select import overlaps
        out["overlaps"] = bool(overlaps(out["a"]["ci95"], out["b"]["ci95"]))
    else:
        out["overlaps"] = None
    return out


def agreement(pre: dict, post: dict) -> dict:
    """두 보정의 **결론**이 같은가 - 부호와 구별 가능성, 그리고 겹침."""
    def shape(side: dict) -> tuple[Any, Any, Any]:
        diff = side.get("diff")
        if not diff or diff.get("point") is None:
            return (None, None, side.get("overlaps"))
        point = float(diff["point"])
        sign = 0 if point == 0 else (1 if point > 0 else -1)
        claimable = bool(diff.get("excludes_zero")
                         and diff.get("separable") is not False)
        return (sign, claimable, side.get("overlaps"))

    a, b = shape(pre), shape(post)
    if a[0] is None or b[0] is None:
        return {"same": None, "why": "한쪽의 값이 없다 - 판정하지 않는다",
                "pre": {"sign": a[0], "order_claimable": a[1], "overlaps": a[2]},
                "post": {"sign": b[0], "order_claimable": b[1], "overlaps": b[2]}}
    same_sign, same_claim = a[0] == b[0], a[1] == b[1]
    same_overlap = (None if a[2] is None or b[2] is None else a[2] == b[2])
    return {
        "same": bool(same_sign and same_claim
                     and (same_overlap is not False)),
        "same_sign": same_sign, "same_order_claimable": same_claim,
        "same_overlap": same_overlap,
        "pre": {"sign": a[0], "order_claimable": a[1], "overlaps": a[2]},
        "post": {"sign": b[0], "order_claimable": b[1], "overlaps": b[2]},
        "why": ("부호와 구별 가능성(그리고 겹침)이 두 보정에서 같다"
                if same_sign and same_claim and same_overlap is not False
                else "두 보정에서 결론이 **다르다** - 그대로 적는다")}


def build(*, pre_dir=PRE_DIR, post_dir=POST_DIR, iters: int = st.BOOTSTRAP_ITERS,
          seed: int = st.BOOTSTRAP_SEED, pre_repeat_dir=None,
          post_repeat_dir=None) -> dict:
    """보정 둘을 나란히 본다. 퍼짐은 **보정마다 그 묶음에서** 잰다 (D215).

    D208·D212는 등록 보정 묶음에 반복 측정이 없어 재촬영 전 값을 옮겨 썼고 그
    가정을 `[추정]`으로 적었다. (b)가 등록 보정에서 판독 7개를 두 번 쟀으므로
    각 쪽이 **자기 묶음의 퍼짐**을 쓴다 - 옮겨 쓴 값이 남아 있으면 안 된다.
    """
    pre_spread_report = st.run_to_run_spread(
        spec_dir=pre_dir, repeat_dir=(pre_repeat_dir or st.REPEAT_DIR))
    post_spread_report = (
        st.run_to_run_spread(spec_dir=post_dir, repeat_dir=post_repeat_dir)
        if post_repeat_dir else None)
    spread = pre_spread_report.get("spread_used")
    #: 등록 보정 쪽 반복 측정이 없으면 **옮겨 쓴 값**임을 그대로 적는다
    post_spread = ((post_spread_report or {}).get("spread_used")
                   if post_spread_report else spread)
    units = []
    for tag, a, b, label in UNITS:
        pre = one_side(Path(pre_dir), a, b, spread=spread, iters=iters, seed=seed)
        post = one_side(Path(post_dir), a, b, spread=post_spread, iters=iters,
                        seed=seed)
        units.append({"unit": tag, "a": a, "b": b, "label": label,
                      "pre_reshoot": pre, "registered": post,
                      "agreement": agreement(pre, post)})

    decided = [u for u in units if u["agreement"]["same"] is not None]
    differ = [u for u in units if u["agreement"]["same"] is False]
    return {
        "stage": "f3_calibration_sensitivity", "registered": "D208 (실행 전 커밋)",
        "mark": "[탐색]",
        "calibrations": {
            "pre_reshoot": {"dir": str(pre_dir),
                            "mark": "재촬영 전 보정 하의 결과 (D203·D206)"},
            "registered": {"dir": str(post_dir),
                           "timing": "reports/f3_alarm_timing_coincide.json",
                           "readout_report": "reports/f3_gf_readouts_coincide.json"}},
        "run_to_run": {
            "spread_used": spread,
            "mark": ("[확실]" if post_spread_report else "[추정]"),
            "why": ("퍼짐을 보정마다 그 묶음에서 쟀다 (D215)"
                    if post_spread_report else
                    "퍼짐은 **재촬영 전** 묶음에서 쟀다(판독 7개를 두 번, D202). "
                    "등록 보정 묶음에는 반복 측정이 없어 같은 값을 옮겨 썼다 - "
                    "가정이다"),
            "source": pre_spread_report.get("source"),
            "pre_reshoot": {"spread_used": spread, "mark": "[확실]",
                            "n_repeated": pre_spread_report.get("n_repeated"),
                            "source": pre_spread_report.get("source")},
            "registered": ({"spread_used": post_spread, "mark": "[확실]",
                            "n_repeated": post_spread_report.get("n_repeated"),
                            "source": post_spread_report.get("source")}
                           if post_spread_report else
                           {"spread_used": post_spread, "mark": "[추정]",
                            "n_repeated": 0,
                            "why": "반복 측정이 없다 - 재촬영 전 값을 옮겨 썼다"})},
        "n_units": len(units), "n_decided": len(decided), "n_differ": len(differ),
        "units_that_differ": [f"({u['unit']}) {u['a']} 대 {u['b']}" for u in differ],
        "units": units,
        "cannot_judge": ("(가) GF 특이와 (나)의 분모 전체는 판독 8개로 다시 잴 수 "
                         "없다 - (가)는 Q1 유형 전부, (나)는 유효 판독 11개가 "
                         "필요하다. 이 보고서는 **1단계 판정을 대체하지 않는다**"),
        "note": ("[확실] 학습 없음 · 사람 규칙 · 판독마다 한 번. 통계는 D202의 두 "
                 "실행 회피율 차이(군집 = 환경)이고 1단계와 **같은 절차**다. "
                 "test 분할은 열지 않았다"),
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="보정 민감도 (D208)")
    parser.add_argument("--pre-dir", dest="pre_dir", default=str(PRE_DIR))
    parser.add_argument("--post-dir", dest="post_dir", default=str(POST_DIR))
    #: 보정마다 **그 묶음의** 반복 측정 폴더 (D215)
    parser.add_argument("--pre-repeat-dir", dest="pre_repeat_dir", default=None)
    parser.add_argument("--post-repeat-dir", dest="post_repeat_dir", default=None)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    payload = build(pre_dir=Path(args.pre_dir), post_dir=Path(args.post_dir),
                    pre_repeat_dir=(Path(args.pre_repeat_dir)
                                    if args.pre_repeat_dir else None),
                    post_repeat_dir=(Path(args.post_repeat_dir)
                                     if args.post_repeat_dir else None))
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    print(f"비교 단위 {payload['n_units']}개 · 판정 가능 {payload['n_decided']} · "
          f"결론이 다른 것 {payload['n_differ']}")
    for unit in payload["units"]:
        pre = (unit["pre_reshoot"].get("diff") or {})
        post = (unit["registered"].get("diff") or {})
        agree = unit["agreement"]["same"]
        mark = {True: "같다", False: "**다르다**", None: "판정 불가"}[agree]
        print(f"  ({unit['unit']}) {unit['a']} − {unit['b']:<26s} "
              f"재촬영 전 {pre.get('point')} {pre.get('ci95') or ''} / "
              f"등록 {post.get('point')} {post.get('ci95') or ''} → {mark}")
    print(f"[sensitivity] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
