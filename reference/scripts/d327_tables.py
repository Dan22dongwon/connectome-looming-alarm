"""D327 표: ⑥ 대 섞기 GF (2차) — **등록된 판정 문안 그대로** 적용한다.

판정 (D327, 결과 보기 전에 등록) `[확실]`

- **(다) v2** = "⑥이 전역 섞기 GF 실현 **전부**보다 높다". 각 짝 차이(⑥ − 섞기 s_i)의
  **95 % 구간이 0을 포함하지 않는가**로만 판정한다 — **퍼짐 조건은 쓰지 않는다**
  (실험 C에는 학습이 없어 실행 간 퍼짐이 구조적으로 없다, D316과 같은 이유).
  **하나라도** 구간이 0을 품거나 부호가 반대면 **"2차에서 성립하지 않는다"**로 적고,
  그때는 D233 (ㄹ)의 문안을 쓴다 — 되살리려 지표를 바꾸지 않는다.
- **(e) v2** = ⑥ − 반구 보존 GF의 **부호와 구별 가능성이 1차와 같은가**. 1차는 섞기가
  더 높았고(−0.0468 ~ −0.1152) 섞기 쪽 **GF 입력 합이 늘어난 교란**이 있었다
  (D231·D234) → v2에서도 입력 합을 **같이 적고** "섞기가 더 좋다"로 **읽지 않는다**.

구간은 **독립 표본 부트스트랩**이다(D314·D327): 계획 번호를 ⑥에 맞췄더라도 같은 공
계획에서 결과가 27~36 % 뒤집히고(D322) ⑥의 원 실행은 칸마다 에피소드 수가 다르다.
장면 짝을 맞댄 차는 **보탬으로** 병기한다.

없는 칸은 **0으로 메우지 않고 빼고**, 어느 칸이 없는지 적는다(규칙 5).

    python scripts/d327_tables.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.f3_expC_table import CELLS, FLOOR, cell_flags, diff_stats, wilson  # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
OUT = REPORTS / "f3_d327_tables.json"
GF = "circuit_gf"
GLOBAL = [f"circuit_shuffled_gf_s{s}" for s in (1, 2, 3, 4, 5)]
HEMI = ["circuit_hemi_gf_s3", "circuit_hemi_gf_s2"]
#: 1차 값 (등록 보정, `reports/f3_hemi_table.json`) - v2와 맞대기 위한 참조값
V1_DIFF = {"circuit_shuffled_gf_s1": 0.1310, "circuit_shuffled_gf_s2": 0.1088,
           "circuit_shuffled_gf_s3": 0.1542, "circuit_shuffled_gf_s4": 0.0987,
           "circuit_shuffled_gf_s5": 0.1194,
           "circuit_hemi_gf_s3": -0.0468, "circuit_hemi_gf_s2": -0.1152}
RECORDS = {"main": {"gf": "f3_expC_records_{}.json",
                    "global": "f3_d327_global_records_{}.json",
                    "hemi": "f3_d327_hemi_records_{}.json"},
           "sec": {"gf": "f3_expC_sec_records_{}.json",
                   "global": "f3_d327_sec_records_{}.json",
                   "hemi": "f3_d327_sec_records_{}.json"}}


#: D292 (2)의 문턱 - 캡처 실현 헛경보 차가 이보다 크면 짝 판정에 `[불확실]`을 붙인다
FA_GAP_FLAG = 0.03
#: ⑥의 캡처 보정 (2차 주 판독, D310)
GF_TIMING = REPORTS / "f3_alarm_timing_v5c_pooled_fa010.json"
#: 새 판독의 캡처 보정 (D327 (ㄱ))
READOUT_REPORT = REPORTS / "f3_gf_readouts_v5c.json"
#: 판독마다 **자기 보정**으로 FA 차를 잰다 `[확실]`: 보조 판독은 ⑥도 판독도
#: 로봇 적합 해독기(D313·D327 (ㄷ))로 돌았으므로 주 판독의 dev 적합 보정과 맞대면
#: 작동점이 어긋난 비교가 된다.
CALIBRATION = {
    "main": (GF_TIMING, READOUT_REPORT),
    "sec": (REPORTS / "f3_alarm_timing_v5c_robot_fa010.json",
            REPORTS / "f3_gf_readouts_v5c_robot.json"),
}


def capture_fa_gaps(*, timing=None, readouts=None) -> dict:
    """⑥과 각 판독의 **캡처 실현 헛경보 차**와 D292 (2) 표시.

    왜 필요한가 `[확실]`: 작동점이 어긋난 짝 비교는 D292 (2)가 `[불확실]`을 요구한다
    (D322가 ⑥−④에 같은 표시를 붙였다). **표시만 하고 판정에서 빼지는 않는다.**
    """
    timing_path = Path(timing or GF_TIMING)
    readout_path = Path(readouts or READOUT_REPORT)
    if not timing_path.is_file() or not readout_path.is_file():
        return {"status": "보정 파일이 없다", "flagged": [], "gaps": {}}
    rows = json.loads(timing_path.read_text(encoding="utf-8"))["rows"]
    gf = [r for r in rows if r.get("detector") == GF
          and r.get("dataset") == "capture"
          and r.get("reading") == "해독기 확률"]
    if not gf:
        return {"status": "⑥의 캡처 줄이 없다", "flagged": [], "gaps": {}}
    base = float(gf[0]["false_alarm_rate"])
    out, flagged = {}, []
    for name, row in json.loads(readout_path.read_text(encoding="utf-8"))["readouts"].items():
        capture = row.get("capture") or {}
        if capture.get("false_alarm_rate") is None:
            out[name] = None
            continue
        gap = round(abs(float(capture["false_alarm_rate"]) - base), 4)
        out[name] = gap
        if gap > FA_GAP_FLAG:
            flagged.append(name)
    return {"status": "쟀다", "gf_false_alarm_rate": base, "threshold": FA_GAP_FLAG,
            "gaps": out, "flagged": sorted(flagged),
            "rule": ("D292 (2): 캡처 실현 헛경보 차가 0.03을 넘으면 그 짝 판정에 "
                     "`[불확실]`을 붙인다 - 표시만 하고 판정에서 빼지 않는다")}


def quality_marks(readouts=None) -> dict:
    """D296 품질 관문 - 떼어 둔 층의 방향 정답률이 문턱 밑이면 `[불확실]`.

    왜 여기서 읽는가 `[확실]`: 관문은 (ㄷ)에서 이미 판정돼 판독 보고서의 `quality`에
    적혀 있다. 표시는 **짝 판정에 붙이기만** 하고 판정에서 빼지 않는다(D296).
    """
    path = Path(readouts or READOUT_REPORT)
    if not path.is_file():
        return {}
    out = {}
    for name, row in json.loads(path.read_text(encoding="utf-8"))["readouts"].items():
        quality = row.get("quality") or {}
        if not quality:
            continue
        out[name] = {"direction_accuracy_min": quality.get("direction_accuracy_min"),
                     "gate": quality.get("direction_gate"),
                     "mark": quality.get("mark", ""),
                     "reason": quality.get("mark_reason", "")}
    return out


def mark_for(name: str, fa: dict, quality: dict | None = None) -> str:
    """그 판독의 짝 비교에 붙일 표시 (없으면 빈 문자열).

    두 근거가 있다 `[확실]`: (1) D292 (2) 캡처 실현 헛경보 차 > 0.03 ·
    (2) D296 품질 관문. 어느 하나라도 걸리면 `[불확실]`이다.
    """
    if name in (fa or {}).get("flagged", []):
        return "[불확실]"
    return "[불확실]" if ((quality or {}).get(name) or {}).get("mark") else ""


def excludes_zero(ci) -> bool:
    """구간이 0을 **포함하지 않는가**. 끝이 0이면 포함으로 본다 (보수적)."""
    low, high = float(ci[0]), float(ci[1])
    return low > 0.0 or high < 0.0


def verdict_da(pairs: dict, fa: dict | None = None,
               quality: dict | None = None) -> dict:
    """(다) v2 판정 — 등록 문안 그대로. `pairs[name] = {"cell_mean", "cell_mean_ci95"}`."""
    missing = [n for n in GLOBAL if n not in pairs]
    rows = {}
    for name in GLOBAL:
        got = pairs.get(name)
        if got is None:
            rows[name] = {"status": "측정 없음"}
            continue
        point, ci = float(got["cell_mean"]), got["cell_mean_ci95"]
        rows[name] = {"point": point, "ci95": list(ci),
                      "excludes_zero": excludes_zero(ci),
                      "gf_higher": point > 0.0,
                      "holds": bool(point > 0.0 and excludes_zero(ci)),
                      "capture_fa_gap": (fa or {}).get("gaps", {}).get(name),
                      "quality": (quality or {}).get(name),
                      "mark": mark_for(name, fa, quality)}
    measured = [n for n in GLOBAL if "holds" in rows[n]]
    failed = [n for n in measured if not rows[n]["holds"]]
    if missing:
        verdict, wording = "미완", ("전역 실현 다섯 중 "
                                    f"{len(measured)}개만 측정됐다 - 판정하지 않는다")
    elif failed:
        verdict = "성립하지 않는다"
        wording = ("**(다)는 2차에서 성립하지 않는다** - " + " · ".join(
            f"{n}: {rows[n]['point']:+.4f} {rows[n]['ci95']}" for n in failed)
            + ". D233 (ㄹ)의 문안대로 'v1의 배선 효과는 느린 몸 조건에 한정된다'로 "
              "적고 지표를 바꾸지 않는다")
    else:
        verdict = "성립한다"
        marked = [n for n in measured if rows[n]["mark"]]
        # 표시의 **근거를 판독마다** 적는다 `[확실]`: D292 (2)(캡처 FA 차 > 0.03)와
        # D296(떼어 둔 층 방향 정답률 < 문턱)은 다른 규칙이다
        reasons = []
        for name in marked:
            why = []
            if name in (fa or {}).get("flagged", []):
                why.append(f"D292 (2) 캡처 FA 차 {rows[name]['capture_fa_gap']}")
            gate = (quality or {}).get(name) or {}
            if gate.get("mark"):
                why.append(f"D296 관문 떼어 둔 방향 {gate.get('direction_accuracy_min')}"
                           f" < {gate.get('gate')}")
            reasons.append(f"{name}({' · '.join(why)})")
        wording = ("**⑥이 전역 섞기 GF 실현 다섯 전부보다 높다** (각 짝 차이의 95 % "
                   "구간이 0을 포함하지 않는다) - 1차 (다)와 같은 방향이다"
                   + (f". 단 {len(marked)}개 실현에 `[불확실]`이 붙는다 - "
                      + " · ".join(reasons) if marked else ""))
    return {"registered": "D327 · D201 (c) · D208", "rows": rows,
            "measured": measured, "failed": failed, "missing": missing,
            "verdict": verdict, "wording": wording,
            "statistic": "독립 표본 부트스트랩 칸 평균 (D314·D327) · 퍼짐 조건 없음"}


def verdict_e(pairs: dict, input_sums: dict | None = None,
              fa: dict | None = None, quality: dict | None = None) -> dict:
    """(e) v2 판정 — 1차와 **부호·구별 가능성**을 맞대고 입력 합 교란을 병기한다."""
    rows = {}
    for name in HEMI:
        got = pairs.get(name)
        if got is None:
            rows[name] = {"status": "측정 없음"}
            continue
        point, ci = float(got["cell_mean"]), got["cell_mean_ci95"]
        v1 = V1_DIFF[name]
        rows[name] = {"point": point, "ci95": list(ci),
                      "excludes_zero": excludes_zero(ci),
                      "v1_point": v1,
                      "same_sign_as_v1": (point > 0) == (v1 > 0),
                      "gf_input_sum_ratio": (input_sums or {}).get(name),
                      "capture_fa_gap": (fa or {}).get("gaps", {}).get(name),
                      "quality": (quality or {}).get(name),
                      "mark": mark_for(name, fa, quality)}
    measured = [n for n in HEMI if "point" in rows[n]]
    if not measured:
        return {"registered": "D218 · D229 · D234 · D327", "rows": rows,
                "verdict": "미완", "wording": "반구 보존 실현이 측정되지 않았다"}
    same = all(rows[n]["same_sign_as_v1"] for n in measured)
    verdict = "1차와 같다" if same else "1차와 다르다"
    wording = ("(e) v2: " + " · ".join(
        f"{n} {rows[n]['point']:+.4f} {rows[n]['ci95']} (1차 {rows[n]['v1_point']:+.4f})"
        for n in measured)
        + ". **섞기 쪽 GF 입력 합이 늘어난 교란을 같이 읽는다** - 입력 합을 고정하지 "
          "않았으므로 '섞기가 더 좋다'로 읽지 않는다 (D231·D234)")
    return {"registered": "D218 · D229 · D234 · D327", "rows": rows,
            "measured": measured, "verdict": verdict, "wording": wording}


def gf_input_sums(names=None) -> dict:
    """진짜·섞기 그래프에서 **GF로 들어가는 시냅스 합**. (e)의 교란을 적기 위해 센다."""
    from src.connectome import shuffle as shuf
    from src.eval.compare import load_context

    ctx = load_context("dev", pilot_config=str(PROJECT_ROOT / "configs"
                                                / "F3_connectome.yaml"))
    gf_ids = {str(x) for x in ctx.neurons.loc[
        (ctx.neurons["role"] == "output")
        & (ctx.neurons["cell_type"] == "DNp01"), "neuron_id"]}

    def total(edges):
        mine = edges[edges["post_id"].astype(str).isin(gf_ids)]
        return float(mine["synapse_count"].sum())

    intact = total(ctx.edges)
    out = {"intact": intact, "ratio": {}}
    for name in (names or GLOBAL + HEMI):
        seed = int(name.rsplit("_s", 1)[1])
        if name.startswith("circuit_hemi_gf_s"):
            edges, _ = shuf.shuffle_edges_within_hemisphere(
                ctx.edges, seed=seed, scope_pre_types=("LC4", "LPLC2"))
        else:
            edges, _ = shuf.shuffle_edges(ctx.edges, seed=seed)
        out["ratio"][name] = round(total(edges) / intact, 4) if intact else None
    return out


def family_span(pairs: dict, names) -> dict:
    """묶음 값 - 최저·중앙·최고 (한 실현만 보고 폭을 숨기지 않는다, D208)."""
    got = sorted((float(pairs[n]["cell_mean"]), n) for n in names if n in pairs)
    if not got:
        return {"n": 0}
    return {"n": len(got), "min": got[0][0], "min_readout": got[0][1],
            "median": got[len(got) // 2][0], "max": got[-1][0],
            "max_readout": got[-1][1]}


def load_rows(name: str) -> dict | None:
    path = REPORTS / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def group_of(readout: str) -> str:
    return "hemi" if readout.startswith("circuit_hemi_") else "global"


def cells_for(reading: str) -> list:
    """판정 칸 - 바닥 칸은 빼고(D311), 보조 판독은 6.4·7.4 m 네 칸이다(D304)."""
    cells = [c for c in CELLS if c not in FLOOR]
    if reading == "sec":
        cells = [c for c in cells if c[0] in ("6p4", "7p4")]
    return cells


def marks_before_fix(reading: str, fa_now: dict, quality: dict) -> dict:
    """**사후 변경 전**의 표시를 나란히 남긴다 (D334).

    왜 남기는가 `[확실]`: 보조 판독의 표시 규칙(판독마다 자기 보정으로 캡처 FA 차를
    재는 것)은 **결과를 본 뒤에** 고쳤다. 고치기 전에는 보조 표도 **주 판독의 dev 적합
    보정**(`f3_gf_readouts_v5c.json`)으로 FA 차를 쟀고 D296 관문도 보지 않았다.
    어느 짝의 표시가 바뀌었는지 보이려고 **두 방식을 모두** 적는다 - 판정(구간이 0을
    포함하는가)은 어느 쪽에서도 같다.
    """
    timing_path, readout_path = CALIBRATION["main"]
    fa_old = capture_fa_gaps(timing=timing_path, readouts=readout_path)
    rows = {}
    for name in GLOBAL + HEMI:
        before = mark_for(name, fa_old)          # 고치기 전: FA 차만 봤다
        after = mark_for(name, fa_now, quality)  # 고친 뒤: FA 차 + D296
        gate = (quality or {}).get(name) or {}
        rows[name] = {
            "mark_before": before, "mark_after": after, "changed": before != after,
            "fa_gap_before": fa_old.get("gaps", {}).get(name),
            "fa_gap_after": (fa_now or {}).get("gaps", {}).get(name),
            "d296_mark": gate.get("mark", ""),
            "d296_direction_min": gate.get("direction_accuracy_min"),
        }
    return {"registered": "사후 변경 (D334) - 결과를 본 뒤에 고친 **표시 규칙**이다",
            "calibration_before": {"gf_timing": timing_path.name,
                                   "readouts": readout_path.name},
            "rows": rows,
            "changed": sorted(n for n, r in rows.items() if r["changed"]),
            "verdict_unchanged": ("[확실] 판정 규칙(짝 차이의 95 % 구간이 0을 포함하는가)은 "
                                  "고치지 않았다 - 바뀐 것은 `[불확실]` 표시와 그 근거뿐이다"),
            "note": ("[확실] 고치기 전 방식 = 주 판독의 dev 적합 보정으로 캡처 FA 차를 재고 "
                     "D296 관문을 보지 않는다. 고친 뒤 = 판독의 **자기 보정**(보조는 로봇 "
                     "적합)으로 FA 차를 재고 D296 관문을 함께 본다")}


def build(reading: str = "main", cells: list | None = None) -> dict:
    cells = list(cells) if cells is not None else cells_for(reading)
    patterns = RECORDS[reading]
    flags: dict = {}
    per_cell: dict = {}
    skipped: list[str] = []
    for cell in cells:
        tag = f"d{cell[0]}_off{cell[1]}"
        gf_rows = load_rows(patterns["gf"].format(tag))
        if gf_rows is None:
            skipped.append(f"{tag}: ⑥ 기록 없음"); continue
        here = {GF: cell_flags(gf_rows, GF)}
        for readout in GLOBAL + HEMI:
            rows = load_rows(patterns[group_of(readout)].format(tag))
            if rows is None:
                continue
            got = cell_flags(rows, readout)
            if got:
                here[readout] = got
        for readout, got in here.items():
            flags[(cell, readout)] = got
            k = sum(got)
            per_cell.setdefault(readout, {})[tag] = {
                "n_ball": len(got),
                "avoid": round(k / len(got), 4) if got else None,
                "avoid_ci95": wilson(k, len(got))}
    timing_path, readout_path = CALIBRATION[reading]
    fa = capture_fa_gaps(timing=timing_path, readouts=readout_path)
    quality = quality_marks(readout_path)
    pairs = {}
    for readout in GLOBAL + HEMI:
        usable = [c for c in cells if (c, readout) in flags and (c, GF) in flags]
        if len(usable) != len(cells) or not usable:
            if usable:
                skipped.append(f"{readout}: 칸 {len(usable)}/{len(cells)}만 있다 - "
                               f"짝 비교를 내지 않는다")
            continue
        pairs[readout] = diff_stats(flags, GF, readout, usable)
    return {"stage": "d327_tables", "registered": "D327", "reading": reading,
            "cells": [f"d{c[0]}_off{c[1]}" for c in cells],
            "per_cell": per_cell, "pairs": pairs,
            "family_span": {"global": family_span(pairs, GLOBAL),
                            "hemi_preserving": family_span(pairs, HEMI)},
            "capture_fa": {**fa, "source": {"gf_timing": timing_path.name,
                                             "readouts": readout_path.name}},
            "quality_gate": {"registered": "D296", "rows": quality,
                             "note": ("[확실] 떼어 둔 층의 방향 정답률이 문턱 밑이면 "
                                      "`[불확실]`을 붙이고 **판정은 한다**")},
            "verdict_da": verdict_da(pairs, fa, quality),
            "verdict_e": verdict_e(pairs, fa=fa, quality=quality),
            "marks_before_fix": (marks_before_fix(reading, fa, quality)
                                 if reading == "sec" else None),
            "skipped": skipped,
            "note": ("[확실] 구간은 독립 표본 부트스트랩이다 (D314·D327). 계획 번호를 "
                     "⑥에 맞췄어도 같은 공 계획에서 결과가 27~36 % 뒤집히므로 "
                     "(D322) 짝 상관을 가정하지 않는다. 없는 칸은 0으로 메우지 않고 "
                     "빼고 `skipped`에 적었다")}


def readout_comparison(sec_payload: dict) -> dict:
    """보조 판독과 **같은 칸**에서 주 판독을 다시 세어 맞댄다 (D320과 같은 자).

    왜 다시 세는가 `[확실]`: 주 판정은 7칸, 보조는 4칸이다. 칸이 다르면 두 판독의
    차이인지 칸의 차이인지 가를 수 없다.
    """
    cells = cells_for("sec")
    main_same = build("main", cells=cells)
    rows = {}
    for name, sec in sec_payload["pairs"].items():
        got = main_same["pairs"].get(name)
        if got is None:
            rows[name] = {"status": "주 판독에 그 칸이 없다"}
            continue
        flip = (got["cell_mean"] > 0) != (sec["cell_mean"] > 0)
        rows[name] = {
            "main": got["cell_mean"], "main_ci95": got["cell_mean_ci95"],
            "secondary": sec["cell_mean"], "secondary_ci95": sec["cell_mean_ci95"],
            "sign_flip": flip,
            "ratio_secondary_over_main": (round(sec["cell_mean"] / got["cell_mean"], 3)
                                          if got["cell_mean"] else None),
        }
    flips = sorted(n for n, r in rows.items() if r.get("sign_flip"))
    return {"cells": main_same["cells"], "rows": rows, "sign_flips": flips,
            "note": ("[확실] 같은 4칸이다. 두 판독이 갈리면 D295·D327 등록대로 "
                     "**주 판독을 판정으로 쓰고 차이를 한계로** 보고한다")}


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="D327 표와 판정")
    parser.add_argument("--reading", default="main", choices=("main", "sec"))
    parser.add_argument("--input-sums", action="store_true",
                        help="(e)의 GF 입력 합 교란을 함께 센다 (그래프만, 몇 초)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    payload = build(args.reading)
    if args.reading == "sec":
        payload["readout_comparison"] = readout_comparison(payload)
    if args.input_sums:
        sums = gf_input_sums()
        payload["gf_input_sums"] = sums
        payload["verdict_e"] = verdict_e(
            payload["pairs"], sums["ratio"], fa=payload.get("capture_fa"),
            quality=(payload.get("quality_gate") or {}).get("rows"))
    out = Path(args.out or (REPORTS / f"f3_d327_tables_{args.reading}.json"))
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    print(f"[D327 {args.reading}] 칸 {len(payload['cells'])} · 짝 "
          f"{len(payload['pairs'])}개")
    for readout, got in payload["pairs"].items():
        print(f"  ⑥ − {readout:<24} {got['cell_mean']:+.4f} "
              f"{got['cell_mean_ci95']}")
    print(f"[(다) v2] {payload['verdict_da']['verdict']}: "
          f"{payload['verdict_da']['wording']}")
    print(f"[(e) v2] {payload['verdict_e']['verdict']}")
    for name, row in (payload.get("quality_gate") or {}).get("rows", {}).items():
        if row.get("mark"):
            print(f"  [D296 관문] {name}: 떼어 둔 방향 최저 "
                  f"{row['direction_accuracy_min']} < {row['gate']} → {row['mark']}")
    before = payload.get("marks_before_fix")
    if before:
        print("  --- 표시 사후 변경 (D334): 고치기 전 → 고친 뒤 ---")
        for name, row in before["rows"].items():
            if not row["changed"]:
                continue
            print(f"    {name:24} {row['mark_before'] or '(없음)'} → "
                  f"{row['mark_after'] or '(없음)'}  (FA 차 {row['fa_gap_before']} → "
                  f"{row['fa_gap_after']} · D296 방향 최저 {row['d296_direction_min']})")
        print(f"    바뀐 짝 {len(before['changed'])}개 · 판정은 불변")
    comparison = payload.get("readout_comparison")
    if comparison:
        print("  --- 같은 4칸에서 주 판독 대 보조 판독 ---")
        for name, row in comparison["rows"].items():
            if "main" not in row:
                print(f"    {name}: {row['status']}"); continue
            flip = "  **부호 뒤집힘**" if row["sign_flip"] else ""
            print(f"    {name:24} 주 {row['main']:+.4f} {row['main_ci95']} 대 보조 "
                  f"{row['secondary']:+.4f} {row['secondary_ci95']}{flip}")
    for line in payload["skipped"]:
        print("  빠짐:", line)
    print(f"[적었다] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
