"""P0-4 **실현별 차이**를 기존 기록만으로 파헤친다 (D399 지시 3 · 새 측정 없음).

왜 `[확실]`: 입력량 보존 좌우 교차 섞기 (g)의 다섯 실현은 짝 칸 평균이 +0.0064에서
+0.1029까지 벌어지고, 평균(+0.0426)만 실으면 그 벌어짐이 보이지 않는다. 이 스크립트는
**이미 있는 파일**에서 실현마다의 (ㄱ) 그래프 구조 (ㄴ) 재적합된 판독 (ㄷ) 폐루프
결과를 한 표로 모으고, 그 사이의 **상관**을 적는다.

**인과로 읽지 않는다** `[확실]`: 실현이 **5개뿐**이다. 상관계수는 보고하되
(ㄱ) 두 무리가 있다고 **통계로 확정하지 않고** (ㄴ) 사후에 본 구조 특징을 원인으로
**단정하지 않는다**. 특히 해독기 계수는 그 그래프의 특징에서 **다시 적합된 값**이므로
결과와 **같은 사슬 위에 있는 것**이지 독립 설명 변수가 아니다.

**교차 비율 73.4 %의 분모** `[확실]`: GF 입력 간선 **188개 가운데 138개**다. 그래프
전체 1,160개 간선 가운데로는 **0.119**다. 두 분모를 모든 줄에 함께 적는다.

입력 (전부 기존 파일):
  results/p0/gfio_graph_check.json      그래프 검증 (실현 5개)
  reports/p0/f3_readouts_gfio.json      실현마다 재적합된 해독기
  results/p0/comparison_table.json      실현별 폐루프 네 축
  results/p0/new_arms_table.json        실현 × 칸 회피율
  reports/f3_p0_4_gfio_records_*.json   에피소드 기록 (선행·헛경보·뒤집힘·넘어짐)

    python scripts/p0_4_realization_analysis.py [--apply]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RESULTS = PROJECT_ROOT / "results"
REPORTS = PROJECT_ROOT / "reports"
OUT_JSON = REPORTS / "p0" / "realization_analysis.json"
OUT_MD = REPORTS / "p0" / "realization_analysis.md"
SEEDS = (1, 2, 3, 4, 5)
DETECTOR = "circuit_gfio_gf_s{seed}"
RECORD_GLOB = "f3_p0_4_gfio_records_*.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def pearson(xs: list[float], ys: list[float]) -> float | None:
    """표본 상관계수. 분산이 0이면 **정의되지 않는다** - None으로 둔다(규칙 5)."""
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """순위 상관 (동률은 평균 순위)."""
    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            mean_rank = (i + j) / 2 + 1
            for k in range(i, j + 1):
                out[order[k]] = mean_rank
            i = j + 1
        return out

    return pearson(ranks(xs), ranks(ys))


def crossing_composition(report: dict) -> dict:
    """교차 **뒤** 각 GF의 전시냅스 유형 구성과, 원래와의 차이."""
    gf_ids = list(report["gf_ids"])
    before, after = report["pre_type_mix_before"], report["pre_type_mix_after"]
    out: dict = {"gf_ids": gf_ids, "per_gf": {}}
    moved_total = 0
    for gf in gf_ids:
        b, a = before.get(gf, {}), after.get(gf, {})
        types = sorted(set(b) | set(a))
        per_type = {t: {"before": int(b.get(t, 0)), "after": int(a.get(t, 0)),
                        "delta": int(a.get(t, 0)) - int(b.get(t, 0))} for t in types}
        moved = sum(abs(v["delta"]) for v in per_type.values()) / 2
        moved_total += moved
        n_after = sum(int(a.get(t, 0)) for t in types) or 1
        out["per_gf"][gf] = {
            "per_type": per_type,
            "n_edges_after": int(n_after),
            "lc4_fraction_after": round(int(a.get("LC4", 0)) / n_after, 6),
        }
    out["type_slots_moved"] = int(moved_total)
    fractions = [v["lc4_fraction_after"] for v in out["per_gf"].values()]
    out["lc4_fraction_spread"] = round(max(fractions) - min(fractions), 6)
    return out


def readout_row(readout: dict) -> dict:
    """실현마다 **다시 적합된** 판독의 계수·표준화·성능."""
    alarm = readout.get("alarm") or {}
    direction = readout.get("direction") or {}
    cv = alarm.get("cross_validation") or {}
    dcv = direction.get("cross_validation") or {}
    return {
        "alarm_weights": [round(float(w), 6) for w in alarm.get("weights", [])],
        "alarm_weight_signs": ["+" if float(w) >= 0 else "-"
                               for w in alarm.get("weights", [])],
        "alarm_bias": round(float(alarm.get("bias", float("nan"))), 6),
        "alarm_feature_mean": [round(float(v), 6) for v in alarm.get("mean", [])],
        "alarm_feature_std": [round(float(v), 6) for v in alarm.get("std", [])],
        "alarm_fit_accuracy": alarm.get("fit_accuracy"),
        "alarm_cv_accuracy": cv.get("accuracy"),
        "direction_weights": [round(float(w), 6) for w in direction.get("weights", [])],
        "direction_cv_accuracy": dcv.get("accuracy"),
        "capture_direction_accuracy": readout.get("capture_direction_accuracy"),
        "threshold": readout.get("threshold", (readout.get("operating_point") or {})
                                 .get("threshold")),
    }


def record_row(rows: list[dict]) -> dict:
    """에피소드 기록에서 선행·경보 미발생·헛경보·뒤집힘·충돌·넘어짐."""
    ball = [r for r in rows if r.get("has_ball")]
    null = [r for r in rows if not r.get("has_ball")]
    alarmed = [r for r in ball if r.get("alarmed")]
    leads = sorted(float(r["remaining_s"]) for r in alarmed
                   if r.get("remaining_s") is not None)

    def quantile(values: list[float], q: float):
        if not values:
            return None
        index = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
        return round(values[index], 4)

    return {
        "n_ball": len(ball), "n_null": len(null), "n_alarmed": len(alarmed),
        "alarm_rate": round(len(alarmed) / len(ball), 6) if ball else None,
        "no_alarm_rate": round(1 - len(alarmed) / len(ball), 6) if ball else None,
        "false_alarm_rate": (round(sum(1 for r in null if r.get("alarmed"))
                                   / len(null), 6) if null else None),
        "lead_median_s": quantile(leads, 0.5),
        "lead_q25_s": quantile(leads, 0.25),
        "lead_q75_s": quantile(leads, 0.75),
        "lead_min_s": round(leads[0], 4) if leads else None,
        "lead_max_s": round(leads[-1], 4) if leads else None,
        "direction_accuracy": (round(sum(1 for r in alarmed
                                         if r.get("direction_correct")) / len(alarmed),
                                     6) if alarmed else None),
        "side_flips_mean": (round(sum(float(r.get("side_flips") or 0) for r in ball)
                                  / len(ball), 6) if ball else None),
        "hit_rate": (round(sum(1 for r in ball if r.get("hit")) / len(ball), 6)
                     if ball else None),
        "fell_rate": (round(sum(1 for r in ball if r.get("fell")) / len(ball), 6)
                      if ball else None),
    }


def build() -> dict:
    graph = _load(RESULTS / "p0" / "gfio_graph_check.json")
    readouts = _load(REPORTS / "p0" / "f3_readouts_gfio.json")["readouts"]
    table = {row["key"]: row for row in
             _load(RESULTS / "p0" / "comparison_table.json")["rows"]}["gfio"]
    arms = _load(RESULTS / "p0" / "new_arms_table.json")["arms"]
    records: dict[str, list[dict]] = {}
    for path in sorted(REPORTS.glob(RECORD_GLOB)):
        for row in _load(path)["rows"]:
            records.setdefault(str(row.get("detector")), []).append(row)

    per_seed = {}
    for seed in SEEDS:
        name = DETECTOR.format(seed=seed)
        report = graph["gfio_reports"][str(seed)]
        closed = table["per_seed"][name]
        arm = arms[name]
        per_seed[name] = {
            "seed": seed,
            "graph": {
                "edges_changed": int(report["edges_changed"]),
                "n_gf_in_edges": int(report["n_gf_in_edges"]),
                "n_edges_graph": int(report["n_edges"]),
                # 분모를 **둘 다** 적는다 (지시 3)
                "fraction_of_gf_input_edges": round(
                    int(report["edges_changed"]) / int(report["n_gf_in_edges"]), 6),
                "fraction_of_all_edges": round(
                    int(report["edges_changed"]) / int(report["n_edges"]), 6),
                "n_swaps_applied": int(report["n_swaps_applied"]),
                "n_swaps_skipped_duplicate": int(report["n_swaps_skipped_duplicate"]),
                "gf_ipsilateral_fraction_after": report["gf_ipsilateral_fraction_after"],
                "gf_in_sum_before": report["gf_in_sum_before"],
                "gf_in_sum_after": report["gf_in_sum_after"],
                "gf_in_sum_preserved": bool(report["gf_in_sum_preserved"]),
                "gf_in_sum_ratio": {
                    cell: round(float(report["gf_in_sum_after"][cell])
                                / float(value), 6)
                    for cell, value in report["gf_in_sum_before"].items()},
                "crossing_composition": crossing_composition(report),
            },
            "readout": readout_row(readouts[name]),
            "closed_loop": {
                "paired_cell_mean": closed["paired_cell_mean"],
                "paired_ci95_balls": closed["paired_ci95"],
                "dodge": closed["dodge"],
                "direction_accuracy": closed["direction_accuracy"],
                "lead_median_s": closed["lead_median_s"],
                "false_alarm_rate": closed["false_alarm_rate"],
                "per_cell": arm.get("per_cell"),
            },
            "records": record_row(records.get(name, [])),
        }

    #: 상관 - **탐색적**이다 (실현 5개, 자유도 3). 계수만 적고 p값은 적지 않는다.
    outcome = [per_seed[DETECTOR.format(seed=s)]["closed_loop"]["paired_cell_mean"]
               for s in SEEDS]
    candidates = {
        "lc4_fraction_spread": [per_seed[DETECTOR.format(seed=s)]["graph"]
                                ["crossing_composition"]["lc4_fraction_spread"]
                                for s in SEEDS],
        "type_slots_moved": [per_seed[DETECTOR.format(seed=s)]["graph"]
                             ["crossing_composition"]["type_slots_moved"]
                             for s in SEEDS],
        "alarm_weight_0": [per_seed[DETECTOR.format(seed=s)]["readout"]
                           ["alarm_weights"][0] for s in SEEDS],
        "alarm_weight_1": [per_seed[DETECTOR.format(seed=s)]["readout"]
                           ["alarm_weights"][1] for s in SEEDS],
        "alarm_cv_accuracy": [per_seed[DETECTOR.format(seed=s)]["readout"]
                              ["alarm_cv_accuracy"] for s in SEEDS],
        "closed_loop_direction_accuracy": [per_seed[DETECTOR.format(seed=s)]
                                           ["closed_loop"]["direction_accuracy"]
                                           for s in SEEDS],
        "lead_median_s": [per_seed[DETECTOR.format(seed=s)]["closed_loop"]
                          ["lead_median_s"] for s in SEEDS],
        "false_alarm_rate": [per_seed[DETECTOR.format(seed=s)]["closed_loop"]
                             ["false_alarm_rate"] for s in SEEDS],
    }
    correlations = {}
    for key, values in candidates.items():
        usable = [(float(v), float(o)) for v, o in zip(values, outcome)
                  if v is not None and o is not None]
        if len(usable) < len(SEEDS):
            correlations[key] = {"pearson": None, "spearman": None,
                                 "note": "값이 빠진 실현이 있다 - 재지 않는다 (규칙 5)"}
            continue
        xs = [v for v, _ in usable]
        ys = [o for _, o in usable]
        correlations[key] = {
            "values": xs,
            "pearson": (None if pearson(xs, ys) is None
                        else round(pearson(xs, ys), 4)),
            "spearman": (None if spearman(xs, ys) is None
                         else round(spearman(xs, ys), 4)),
        }

    #: 칸 단위로도 갈리는가 - 실현마다 7칸(바닥 제외)의 짝 차를 나란히 둔다
    cells = sorted({cell for s in SEEDS
                    for cell in (per_seed[DETECTOR.format(seed=s)]["closed_loop"]
                                 ["per_cell"] or {})})
    per_cell_matrix = {}
    for cell in cells:
        row: dict = {}
        for s in SEEDS:
            entry = (per_seed[DETECTOR.format(seed=s)]["closed_loop"]["per_cell"]
                     or {}).get(cell) or {}
            row[f"s{s}"] = entry.get("paired_dodge_diff")
        per_cell_matrix[cell] = row

    return {
        "stage": "p0_4_realization_analysis",
        "registered": "D399 지시 3 (새 측정 없음 - 기존 결과 파일만 읽는다)",
        "date": "2026-11-17",
        "inputs": ["results/p0/gfio_graph_check.json",
                   "reports/p0/f3_readouts_gfio.json",
                   "results/p0/comparison_table.json",
                   "results/p0/new_arms_table.json",
                   f"reports/{RECORD_GLOB}"],
        "crossing_denominators": {
            "edges_changed": 138, "gf_input_edges": 188, "graph_edges": 1160,
            "note": "[확실] 73.4 %는 **GF 입력 간선 188개 가운데 138개**다. 그래프 "
                    "전체 1,160개로는 0.119다. 두 분모를 함께 적는다"},
        "per_seed": per_seed,
        "per_cell_difference": per_cell_matrix,
        "exploratory_correlations": correlations,
        "interpretation_guard": {
            "n_realisations": len(SEEDS),
            "note": "[확실] 실현이 5개뿐이다. (1) 두 무리가 있다고 통계로 확정하지 "
                    "않는다 - 값이 둘로 나뉘어 보인다는 **기술**까지만 한다. "
                    "(2) 상관은 **탐색적**이고 자유도가 3이라 |r|이 쉽게 크다. "
                    "(3) 해독기 계수는 그 그래프에서 **다시 적합된** 값이므로 결과와 "
                    "같은 사슬 위에 있다 - 독립 설명 변수가 아니다 (매개이거나 "
                    "같은 원인의 다른 자국이다)"},
    }


def render(payload: dict) -> str:
    lines = ["# p0_4_realization_analysis — (g) 실현 다섯은 어디서 갈라지는가", "",
             f"- 생성: `scripts/p0_4_realization_analysis.py` · {payload['date']}",
             f"- 등록: {payload['registered']}",
             "- **새 GPU 실행 없음** — 기존 결과·기록 파일만 읽는다.", ""]
    d = payload["crossing_denominators"]
    lines += [f"교차 비율의 분모 `[확실]`: 바뀐 간선 **{d['edges_changed']}**개는 "
              f"**GF 입력 간선 {d['gf_input_edges']}개 가운데**의 수다(73.4 %). "
              f"그래프 전체 {d['graph_edges']}개로는 0.119다.", ""]
    lines += ["## 1. 실현별 한 줄", "",
              "| 실현 | 짝 칸 평균 | 방향 정확도 | 선행 중앙 | 헛경보 | 경보 미발생 | "
              "경보 계수 부호 | 좌 GF의 LC4 비율 | 유형 자리 이동 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name, row in payload["per_seed"].items():
        comp = row["graph"]["crossing_composition"]
        gf0 = comp["gf_ids"][0]
        lines.append(
            f"| 시드 {row['seed']} | {row['closed_loop']['paired_cell_mean']:+.4f} "
            f"| {row['closed_loop']['direction_accuracy']} "
            f"| {row['closed_loop']['lead_median_s']} s "
            f"| {row['closed_loop']['false_alarm_rate']} "
            f"| {row['records']['no_alarm_rate']} "
            f"| {''.join(row['readout']['alarm_weight_signs'])} "
            f"| {comp['per_gf'][gf0]['lc4_fraction_after']} "
            f"| {comp['type_slots_moved']} |")
    lines += ["", "## 2. 탐색적 상관 (실현 5개 — 확정이 아니다)", "",
              "| 변수 | 피어슨 r | 스피어만 ρ |", "|---|---|---|"]
    for key, value in payload["exploratory_correlations"].items():
        lines.append(f"| {key} | {value.get('pearson')} | {value.get('spearman')} |")
    lines += ["", payload["interpretation_guard"]["note"], ""]
    lines += ["## 3. 칸마다의 짝 차 (실현 × 칸)", "",
              "| 칸 | " + " | ".join(f"s{s}" for s in SEEDS) + " |",
              "|---|" + "---|" * len(SEEDS)]
    for cell, row in payload["per_cell_difference"].items():
        lines.append(f"| {cell} | " + " | ".join(
            ("—" if row.get(f's{s}') is None else f"{float(row[f's{s}']):+.4f}")
            for s in SEEDS) + " |")
    return "\n".join(lines) + "\n"


DOC = PROJECT_ROOT / "revision" / "p0_4_realization_analysis.md"
BEGIN = "<!-- GENERATED:realization_analysis -->"
END = "<!-- /GENERATED:realization_analysis -->"


def apply_to_doc(body: str) -> bool:
    """보고서의 표 블록을 **스크립트가 만든 것으로** 갈아 넣는다 (손입력 금지)."""
    if not DOC.is_file():
        print(f"문서가 없다: {DOC.relative_to(PROJECT_ROOT)}")
        return False
    text = DOC.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text:
        print(f"표식이 없다: {BEGIN} … {END}")
        return False
    head, rest = text.split(BEGIN, 1)
    _old, tail = rest.split(END, 1)
    DOC.write_text(head + BEGIN + "\n" + body + END + tail, encoding="utf-8")
    print(f"→ {DOC.relative_to(PROJECT_ROOT)} 의 표 블록을 갈아 넣었다")
    return True


def main(argv=None) -> int:
    apply = "--apply" in (argv or sys.argv[1:])
    payload = build()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    body = render(payload)
    OUT_MD.write_text(body, encoding="utf-8")
    print(f"→ {OUT_JSON.relative_to(PROJECT_ROOT)}")
    print(f"→ {OUT_MD.relative_to(PROJECT_ROOT)}")
    if apply:
        return 0 if apply_to_doc(body) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
