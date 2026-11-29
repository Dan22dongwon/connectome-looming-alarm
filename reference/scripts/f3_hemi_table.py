"""(e) **반구 보존 섞기** 판정표 (D218 · D229 · D231, GPU 0).

판정 기준은 **실행 전에** 등록했다 (D218):

> 진짜가 반구 보존 섞기 실현 **5개 전부**보다 높으면(각 차이의 구간이 0을 빼고
> **그리고** 차이가 실행 간 퍼짐보다 크면) → "**좌우 분리를 넘는 배선 구조도
> 기여한다**". 아니면 → "**기여하는 구조는 주로 좌우 분리다**". 어느 쪽이든
> 그대로 보고한다.

**해석을 가르는 규칙도 등록했다** (D231):

- **hemi2 = 주 시험** — 반구별 총 입력이 **정확히 보존**되므로 입력 양이 고정된
  채 배선만 흩어진다.
- **GF = 보조** — 섞기 쪽 GF 입력 합이 **오히려 늘어난다**(104~132 %). 진짜가
  높으면 "입력 감소" 대안이 배제되고, 진짜가 높지 않으면 상승분을 입력 증가와
  **분리할 수 없다**.

통계는 D202 그대로: 두 **실행**의 회피율 차이, **군집 = 환경 32**. 퍼짐은 등록
보정 묶음에서 직접 잰 **0.0273**(D220).

    python scripts/f3_hemi_table.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f3_readouts as ro                       # noqa: E402
from scripts import f3_spec_table as spec                   # noqa: E402

HEMI_DIR = PROJECT_ROOT / "reports" / "f3_spec_hemi"
SPEC_DIR = PROJECT_ROOT / "reports" / "f3_spec_coincide"
GRAPH_DIR = PROJECT_ROOT / "data" / "derived" / "v0.3.0"
OUT = PROJECT_ROOT / "reports" / "f3_hemi_table.json"
SPREAD = 0.0273
GF = "circuit_gf"
HEMI2 = "circuit_pattern_hemi2"
SEEDS = ro.SHUFFLE_SEEDS


def reading_rule() -> dict:
    """D231이 등록한 **해석을 가르는 규칙**. 결과를 보기 전에 적었다."""
    return {
        "registered": "D231 (결과 전 커밋)",
        "hemi2": ("**주 시험** - 반구별 총 입력이 정확히 보존되므로 입력 양이 "
                  "고정된 채 배선만 흩어진다. 교란 없이 읽는다"),
        "gf": ("**보조** - 섞기 쪽 GF 입력 합이 **늘어난다**(104~132 %). 진짜가 "
               "높으면 '입력 합 감소' 대안이 배제되고, 진짜가 높지 않으면 그 "
               "상승분을 **입력 증가와 분리할 수 없다**"),
        "nonlinearity": ("발화는 입력 합의 선형 함수가 아니다 - '양이 같으니 양의 "
                         "효과가 0'이라고는 적지 않는다 `[추정]`"),
    }


def verdict(diffs: Sequence[Mapping[str, Any]], *, label: str) -> dict:
    """D218의 등록 판정. 값이 없으면 **판정하지 않는다**(규칙 5)."""
    missing = [d for d in diffs if d.get("point") is None]
    beaten = [d for d in diffs if d.get("order_claimable")
              and float(d.get("point") or 0.0) > 0.0]
    higher = [d for d in diffs if d.get("point") is not None
              and float(d["point"]) < 0.0 and d.get("order_claimable")]
    not_beaten = [d for d in diffs
                  if d.get("point") is not None and d not in beaten]
    holds = None if missing else bool(diffs and len(beaten) == len(diffs))
    if holds is None:
        reading = "판정하지 않는다"
    elif holds:
        reading = (f"{label}: 진짜가 반구 보존 섞기 실현 {len(diffs)}개 **전부**보다 "
                   "높다 → **좌우 분리를 넘는 배선 구조도 기여한다** (D218의 등록 문구)")
    else:
        tail = (f" 그 가운데 **{len(higher)}개는 섞기가 더 높다**"
                if higher else "")
        reading = (f"{label}: 진짜가 실현 전부보다 높지 않다({len(not_beaten)}개 "
                   f"미달).{tail} → **기여하는 구조는 주로 좌우 분리다** "
                   "(D218의 등록 문구)")
    return {
        "registered": "D218 (실행 전 커밋)", "label": label,
        "n_realisations": len(diffs), "n_beaten": len(beaten),
        "n_not_beaten": len(not_beaten), "n_shuffle_higher": len(higher),
        "n_missing": len(missing), "holds": holds, "reading": reading,
        "criterion": ("각 차이의 구간이 0을 빼고 **그리고** 차이 > 실행 간 퍼짐 "
                      f"{SPREAD} (D202·D220)"),
        "reason": ("실현 가운데 값이 없는 것이 있다 - 판정하지 않는다 (규칙 5)"
                   if missing else "실현 전부를 보았다"),
    }


def input_sums(*, graph_dir=GRAPH_DIR, seeds=SEEDS) -> dict:
    """실현별 **입력 합** (D231). GF는 세포별, hemi2는 반구별 총합."""
    import pandas as pd

    from src.connectome import shuffle as shuf

    edges = pd.read_parquet(Path(graph_dir) / "edges.parquet")
    neurons = pd.read_parquet(Path(graph_dir) / "neurons.parquet")
    side_of = {str(r["neuron_id"]): str(r["side"])
               for r in neurons.to_dict("records")}
    gf_ids = [str(x) for x in neurons.loc[
        (neurons["role"] == "output")
        & (neurons["cell_type"] == ro.GF_CELL_TYPE), "neuron_id"]]

    def cell_sums(frame):
        got = frame[frame["post_id"].astype(str).isin(gf_ids)]
        return got.groupby(got["post_id"].astype(str))["synapse_count"].sum().to_dict()

    def hemi_sums(frame):
        return frame.groupby(frame["pre_side"].astype(str))["synapse_count"].sum().to_dict()

    base_cells, base_hemi = cell_sums(edges), hemi_sums(edges)
    out = {}
    for seed in seeds:
        shuffled, _ = shuf.shuffle_edges_within_hemisphere(
            edges, seed=int(seed), scope_pre_types=("LC4", "LPLC2"))
        cells, hemi = cell_sums(shuffled), hemi_sums(shuffled)
        out[str(seed)] = {
            "gf_cells": {side_of[k]: {"real": int(v), "shuffled": int(cells.get(k, 0)),
                                      "ratio": round(cells.get(k, 0) / v, 4)}
                         for k, v in base_cells.items()},
            "hemisphere_totals": {k: {"real": int(v),
                                      "shuffled": int(hemi.get(k, 0)),
                                      "ratio": round(hemi.get(k, 0) / v, 6)}
                                  for k, v in base_hemi.items()},
            "hemisphere_totals_preserved": all(
                abs(hemi.get(k, 0) - v) < 1e-9 for k, v in base_hemi.items()),
        }
    return out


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


def _seed_in(name: str) -> int | None:
    """이름 끝의 `_s<숫자>`에서 시드를 읽는다. 없으면 `None`(추측하지 않는다)."""
    tail = name.rsplit("_s", 1)
    if len(tail) == 2 and tail[1].isdigit():
        return int(tail[1])
    return None


def _arm(real_name, shuffle_names, *, real_dir, shuffle_dir, spread, iters, seed):
    real_rows = _records(Path(real_dir) / f"records_{real_name}.json")
    out = []
    for name in shuffle_names:
        row = _loop_row(Path(shuffle_dir) / f"f3_spec_{name}.json")
        rows = _records(Path(shuffle_dir) / f"records_{name}.json")
        entry = {"readout": name,
                 #: 접미사 없는 `circuit_shuffled_gf`는 설정의 `pilot.seed`를 쓴다 -
                 #: 이름에서 시드를 못 읽으면 **`None`**으로 두고 꾸미지 않는다
                 "shuffle_seed": _seed_in(name),
                 "avoid_rate": (row or {}).get("avoid_rate"),
                 "ci95": (row or {}).get("ci95"),
                 "status": ("측정" if row else "실행이 없다")}
        if rows and real_rows:
            diff = spec.run_diff_by_env(real_rows, rows, iters=iters, seed=seed,
                                        run_to_run=spread)
            diff.pop("per_env", None)
            entry.update(diff)
        else:
            entry.update({"point": None, "ci95_diff": None,
                          "excludes_zero": None, "separable": None,
                          "order_claimable": None,
                          "reason": "기록이 없다 - 0으로 메우지 않는다"})
        out.append(entry)
    return out


def build(*, hemi_dir=HEMI_DIR, spec_dir=SPEC_DIR, graph_dir=GRAPH_DIR,
          spread: float = SPREAD, iters: int = spec.BOOTSTRAP_ITERS,
          seed: int = spec.BOOTSTRAP_SEED) -> dict:
    hemi_gf = [f"{ro.HEMI_GF_PREFIX}{s}" for s in SEEDS]
    hemi_h2 = [f"{ro.HEMI_HEMI2_PREFIX}{s}" for s in SEEDS]
    legacy_gf = [ro.SHUFFLED_GF] + [f"{ro.SHUFFLED_GF_PREFIX}{s}" for s in SEEDS]
    legacy_h2 = [f"{ro.PATTERN_HEMI2_PREFIX}{s}" for s in SEEDS]

    arms = {
        "gf_hemisphere_preserving": _arm(
            GF, hemi_gf, real_dir=spec_dir, shuffle_dir=hemi_dir,
            spread=spread, iters=iters, seed=seed),
        "hemi2_hemisphere_preserving": _arm(
            HEMI2, hemi_h2, real_dir=spec_dir, shuffle_dir=hemi_dir,
            spread=spread, iters=iters, seed=seed),
        "gf_hemisphere_ignoring_legacy": _arm(
            GF, legacy_gf, real_dir=spec_dir, shuffle_dir=spec_dir,
            spread=spread, iters=iters, seed=seed),
        "hemi2_hemisphere_ignoring_legacy": _arm(
            HEMI2, legacy_h2, real_dir=spec_dir, shuffle_dir=spec_dir,
            spread=spread, iters=iters, seed=seed),
    }
    real = {name: {"avoid_rate": (_loop_row(Path(spec_dir) / f"f3_spec_{name}.json")
                                  or {}).get("avoid_rate"),
                   "ci95": (_loop_row(Path(spec_dir) / f"f3_spec_{name}.json")
                            or {}).get("ci95")}
            for name in (GF, HEMI2)}
    return {
        "stage": "f3_hemi_table", "registered": "D218 · D229 · D231",
        "no_gpu": True, "hemi_dir": str(hemi_dir), "spec_dir": str(spec_dir),
        "calibration": ("등록 보정 (D206) - f3_alarm_timing_coincide.json · "
                        "적합은 새 파일 f3_gf_readouts_hemi.json (D225)"),
        "run_to_run_spread": {"value": spread, "mark": "[확실]",
                              "source": "등록 보정 묶음에서 직접 쟀다 (D220)"},
        "real": real, "arms": arms,
        "input_sums": input_sums(graph_dir=graph_dir),
        "reading_rule": reading_rule(),
        "verdict": {
            "hemi2_primary": verdict(arms["hemi2_hemisphere_preserving"],
                                     label="hemi2 (주 시험)"),
            "gf_secondary": verdict(arms["gf_hemisphere_preserving"],
                                    label="GF (보조)"),
            "legacy_for_contrast": {
                "gf": verdict(arms["gf_hemisphere_ignoring_legacy"],
                              label="GF 대 **전역** 섞기 (대비용, 이미 (다)에서 판정)"),
                "hemi2": verdict(arms["hemi2_hemisphere_ignoring_legacy"],
                                 label="hemi2 대 **전역** 섞기 (대비용, D204)")}},
        "note": ("[확실] 학습 없음 · 판독마다 한 번 · 통계는 D202(군집 = 환경 32). "
                 "두 귀무 모형을 나란히 적었다 - 전역 섞기는 좌우 분리까지 없애고, "
                 "반구 보존 섞기는 좌우 분리를 남긴 채 반구 안 배선만 흩는다. "
                 "test 분할은 열지 않았다"),
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="(e) 반구 보존 섞기 판정표 (D218)")
    parser.add_argument("--hemi-dir", dest="hemi_dir", default=str(HEMI_DIR))
    parser.add_argument("--spec-dir", dest="spec_dir", default=str(SPEC_DIR))
    parser.add_argument("--spread", type=float, default=SPREAD)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    payload = build(hemi_dir=Path(args.hemi_dir), spec_dir=Path(args.spec_dir),
                    spread=args.spread)
    for name, got in payload["real"].items():
        print(f"진짜 {name:<24} 회피 {got['avoid_rate']} {got['ci95'] or ''}")
    for arm, rows in payload["arms"].items():
        print(f"\n[{arm}]")
        for e in rows:
            if e["status"] != "측정":
                print(f"  {e['readout']:<26} {e['status']}")
                continue
            ratio = ""
            block = payload["input_sums"].get(str(e["shuffle_seed"]))
            if block and arm.startswith("gf_hemisphere_pre"):
                cells = block["gf_cells"]
                ratio = ("  입력 합 좌 "
                         f"{cells['left']['ratio']:.1%} · 우 {cells['right']['ratio']:.1%}")
            print(f"  {e['readout']:<26} 회피 {e['avoid_rate']} "
                  f"| 진짜−섞기 {e.get('point')} {e.get('ci95') or ''} "
                  f"구별 {e.get('separable')}{ratio}")
    v = payload["verdict"]
    for key in ("hemi2_primary", "gf_secondary"):
        got = v[key]
        print(f"\n[판정] {got['label']} = {got['holds']}")
        print(f"  {got['reading']}")
    print(f"\n[hemi-table] -> {args.out}")
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
