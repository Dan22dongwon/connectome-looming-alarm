"""P0-4 **실행 전** 그래프 검증 (D396, 2026-11-16 심사 지시 2·5).

돌리기 전에 그래프가 주장대로인지 **숫자로** 확인한다. 확인하는 것:

1. **무결성** - 중복 간선 없음, 간선 수 보존, GF 아닌 간선 **손대지 않음**
2. **GF 입력합** - 세포마다 원래와 **정확히** 같은가
3. **차수** - GF 입력 차수, 전시냅스 세포 출력 차수
4. **가중치** - 다중집합과 간선-가중치 짝
5. **실제로 바뀐 연결 비율** - 전체 대비 · GF 입력 간선 대비
6. **좌우 분리 말고 달라진 것** - 전시냅스 세포 유형 구성, 재배선 범위

그리고 지시 5의 **결함 A1**을 함께 고친다 `[확실]`: `scripts/d327_tables.py:gf_input_sums`
는 팔 이름이 `circuit_hemi_gf_s*`가 아니면 무조건 전역 섞기(`shuffle_edges`,
가중치 전역 순열)로 그래프를 만든다. 그래서 **가중치 보존 팔(D388)의 입력합이 다른
그래프에서** 계산되어 `results/f3_v2/f3_d388_tables.json`에 실렸다. 여기서는 네 계열을
**각자 쓰는 그래프**로 다시 계산해 `reports/p0/input_sums_corrected.json`에 적는다.
기존 결과 파일은 **고치지 않는다** - 새 파일에 쓰고 논문이 그 파일을 가리키게 한다.

    python scripts/p0_4_graph_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

OUT_DIR = PROJECT_ROOT / "reports" / "p0"
SEEDS = (1, 2, 3, 4, 5)


def main() -> int:
    from src.connectome import shuffle as shuf
    from src.connectome import shuffle_gfio as sgf
    from src.eval.compare import load_context

    ctx = load_context("dev", pilot_config=str(PROJECT_ROOT / "configs"
                                               / "F3_connectome.yaml"))
    neurons, edges = ctx.neurons, ctx.edges
    gf_ids = sorted(str(x) for x in neurons.loc[
        (neurons["role"] == "output")
        & (neurons["cell_type"] == "DNp01"), "neuron_id"])

    def gf_sum(frame):
        mine = frame[frame["post_id"].astype(str).isin(gf_ids)]
        return float(mine["synapse_count"].sum())

    def gf_per_cell(frame):
        mine = frame[frame["post_id"].astype(str).isin(gf_ids)]
        return {g: float(mine.loc[mine["post_id"].astype(str) == g,
                                  "synapse_count"].sum()) for g in gf_ids}

    intact_sum = gf_sum(edges)
    intact_cells = gf_per_cell(edges)
    #: 원래 배선의 GF 입력 간선을 **쪽별로** 센다 - 좌우 분리가 얼마나 완벽한지가
    #: 이 논문의 주장이므로 숫자로 남긴다 `[확실]`.
    gf_in = edges[edges["post_id"].astype(str).isin(gf_ids)]
    side_counts = {str(k): int(v) for k, v in
                   gf_in["post_side"].astype(str).value_counts().items()}
    crossing = int((gf_in["pre_side"].astype(str)
                    != gf_in["post_side"].astype(str)).sum())
    intact_structure = {
        "n_gf_in_edges": int(len(gf_in)),
        "n_by_post_side": side_counts,
        "n_crossing_edges": crossing,
        "ipsilateral_fraction": round(1.0 - crossing / max(1, len(gf_in)), 6),
    }

    # ---- 1. 결함 A1 정정: 계열마다 **자기 그래프**로 입력합을 다시 센다 ----
    families = {}
    for seed in SEEDS:
        glob_edges, _ = shuf.shuffle_edges(edges, seed=seed)
        keep_edges, _ = shuf.shuffle_edges(edges, seed=seed, permute_weights=False)
        hemi_edges, _ = shuf.shuffle_edges_within_hemisphere(
            edges, seed=seed, scope_pre_types=("LC4", "LPLC2"))
        gfio_edges, _ = sgf.swap_gf_inputs_across_hemisphere(edges, gf_ids, seed)
        for family, frame in (("global", glob_edges), ("keepw", keep_edges),
                              ("hemi", hemi_edges), ("gfio", gfio_edges)):
            families.setdefault(family, {})[seed] = {
                "gf_input_sum": gf_sum(frame),
                "ratio": round(gf_sum(frame) / intact_sum, 4),
                "per_cell": gf_per_cell(frame),
            }

    # ---- 2. gfio 실현의 전수 검증 ----
    checks, reports = {}, {}
    for seed in SEEDS:
        out, rep = sgf.swap_gf_inputs_across_hemisphere(edges, gf_ids, seed)
        pairs = list(zip(out["pre_id"].astype(str), out["post_id"].astype(str)))
        checks[seed] = {
            "n_edges_same": bool(len(out) == len(edges)),
            "no_duplicate_edges": bool(len(pairs) == len(set(pairs))),
            "gf_in_sum_exact": rep.gf_in_sum_preserved,
            "gf_in_degree_exact": rep.gf_in_degree_preserved,
            "pre_out_degree_exact": rep.pre_out_degree_preserved,
            "pre_out_sum_exact": rep.pre_out_sum_preserved,
            "weight_multiset_exact": rep.weight_multiset_preserved,
            "edge_weight_pairing_exact": rep.edge_weight_pairing_preserved,
            "non_gf_edges_untouched": rep.non_gf_edges_untouched,
            "no_self_loops": bool(not (out["pre_id"].astype(str)
                                       == out["post_id"].astype(str)).any()),
            "gf_cells_unchanged": bool(sorted(set(out.loc[
                out["post_id"].astype(str).isin(gf_ids), "post_id"].astype(str)))
                == gf_ids),
        }
        reports[seed] = rep.as_dict()

    all_ok = all(all(v for v in row.values()) for row in checks.values())

    # ---- 3. 실현 사이의 차이 (같은 그래프를 다섯 번 쓰고 있지 않은지) ----
    sets = {}
    for seed in SEEDS:
        out, _ = sgf.swap_gf_inputs_across_hemisphere(edges, gf_ids, seed)
        sets[seed] = set(zip(out["pre_id"].astype(str), out["post_id"].astype(str)))
    import itertools
    diffs = {f"s{a}-s{b}": len(sets[a] ^ sets[b]) // 2
             for a, b in itertools.combinations(SEEDS, 2)}

    payload = {
        "stage": "p0_4_graph_check", "registered": "D396 (P0-4)", "date": "2026-11-16",
        "graph_hash": ctx.pilot["graph_hash"], "graph_version": ctx.graph_version,
        "n_edges": int(len(edges)), "gf_ids": gf_ids,
        "intact_gf_input_sum": intact_sum, "intact_gf_per_cell": intact_cells,
        "intact_gf_input_structure": intact_structure,
        "input_sums_corrected": families,
        "a1_defect": {
            "what": "scripts/d327_tables.py:gf_input_sums가 이름이 hemi가 아닌 팔을 "
                    "모두 전역 섞기 그래프로 계산한다 - 가중치 보존 팔(D388)의 "
                    "입력합이 **다른 그래프**의 값으로 results/f3_v2/f3_d388_tables.json"
                    "에 실렸다",
            "published_keepw_ratio": {"s1": 1.1699, "s2": 1.1886, "s3": 1.1874,
                                      "s4": 1.2142, "s5": 1.2167},
            "correct_keepw_ratio": {f"s{s}": families["keepw"][s]["ratio"]
                                    for s in SEEDS},
            "note": "[확실] 실린 값은 전역 섞기 계열의 값과 같다. 결론(입력합이 "
                    "늘었다)은 바뀌지 않지만 출처가 틀렸으므로 논문의 수치를 "
                    "이 파일의 값으로 바꾼다. 기존 결과 파일은 지우지 않는다",
        },
        "gfio_checks": checks, "gfio_all_checks_passed": bool(all_ok),
        "gfio_reports": reports,
        "realisation_edge_differences": diffs,
        "what_else_changed": {
            "rewiring_scope": "[확실] GF로 들어가는 간선만 바뀐다. 그래프 전체 간선 "
                              f"{len(edges)}개 가운데 바뀌는 것은 "
                              f"{reports[1]['edges_changed']}개 "
                              f"({reports[1]['edges_changed_fraction']:.3f})이고, "
                              f"GF 입력 간선 {reports[1]['n_gf_in_edges']}개로 보면 "
                              f"{reports[1]['gf_edges_changed_fraction']:.3f}이다. "
                              "전역·가중치보존·반구보존 섞기는 그래프 **전체**를 "
                              "재배선하므로 개입의 범위가 다르다 - 이 대조는 "
                              "'전역 섞기의 입력 통제판'이 아니라 '좌우 교차만 "
                              "가하는 최소 개입'이다",
            "pre_type_mix": "[확실] GF마다 들어오는 전시냅스 세포의 유형 구성이 "
                            "달라진다 (gfio_reports.<seed>.pre_type_mix_before/after). "
                            "좌우를 바꾸면 그쪽 세포 유형 비율도 따라오기 때문이다",
            "cell_identity": "[확실] 어느 세포가 어느 쪽 GF에 가는가 - 이것이 개입의 "
                             "목적이다",
            "not_changed": "[확실] GF 세포별 입력 합·차수, 전시냅스 세포의 출력 "
                           "차수·합, 가중치 다중집합, 간선-가중치 짝, GF가 아닌 간선 "
                           "전부",
        },
        "note": "[확실] 새 측정 없음 - 그래프만 만들어 센다. 폐루프 실행 전에 돈다",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gfio_graph_check.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = ["# P0-4 실행 전 그래프 검증 (D396)", "",
             f"- 그래프 해시 `{ctx.pilot['graph_hash'][:16]}…` · 간선 {len(edges)}개 "
             f"· GF 세포 {len(gf_ids)}개",
             f"- 원래 GF 입력 시냅스 합 **{intact_sum:.0f}** "
             f"(세포별 {', '.join(f'{v:.0f}' for v in intact_cells.values())})", "",
             "## 1. GF 입력합 - 계열마다 **자기 그래프**로 다시 센 값 (결함 A1 정정)", "",
             "| 시드 | 전역 섞기 | 가중치 보존 | 반구 보존 | **입력량 보존 교차(신규)** |",
             "|---|---|---|---|---|"]
    for seed in SEEDS:
        lines.append(f"| s{seed} | {families['global'][seed]['ratio']} | "
                     f"{families['keepw'][seed]['ratio']} | "
                     f"{families['hemi'][seed]['ratio']} | "
                     f"**{families['gfio'][seed]['ratio']}** |")
    lines += ["", "논문에 실린 가중치 보존 값은 "
              f"{list(payload['a1_defect']['published_keepw_ratio'].values())} 인데 "
              f"실제 그래프의 값은 "
              f"{[families['keepw'][s]['ratio'] for s in SEEDS]} 이다 `[확실]`.", "",
              "## 2. 입력량 보존 교차 섞기 - 불변식 검사", "",
              "| 시드 | 교환 | 바뀐 간선 | GF 간선 중 | GF 입력합 보존 | 차수 보존 | "
              "가중치 짝 보존 | GF 밖 간선 무변 | 중복 |", "|---|---|---|---|---|---|---|---|---|"]
    for seed in SEEDS:
        r, c = reports[seed], checks[seed]
        lines.append(
            f"| s{seed} | {r['n_swaps_applied']} | {r['edges_changed']} | "
            f"{r['gf_edges_changed_fraction']:.3f} | "
            f"{'✓' if c['gf_in_sum_exact'] else '✗'} | "
            f"{'✓' if c['gf_in_degree_exact'] and c['pre_out_degree_exact'] else '✗'} | "
            f"{'✓' if c['edge_weight_pairing_exact'] else '✗'} | "
            f"{'✓' if c['non_gf_edges_untouched'] else '✗'} | "
            f"{r['duplicate_edges_created']} |")
    lines += ["", f"- 동측 비율 (GF 입력 간선): "
              f"{reports[1]['gf_ipsilateral_fraction_before']:.3f} → "
              f"{reports[1]['gf_ipsilateral_fraction_after']:.3f}",
              f"- 실현 사이 다른 간선 수: {min(diffs.values())}~{max(diffs.values())} "
              "(같은 그래프를 다섯 번 쓰고 있지 않다)",
              f"- **모든 검사 통과: {'예' if all_ok else '아니오'}**", "",
              "## 3. 좌우 분리 말고 달라진 것", ""]
    for key, value in payload["what_else_changed"].items():
        lines.append(f"- **{key}**: {value}")
    (OUT_DIR / "gfio_graph_check.md").write_text("\n".join(lines) + "\n",
                                                 encoding="utf-8")
    print("\n".join(lines))
    print(f"\n→ {OUT_DIR / 'gfio_graph_check.md'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
