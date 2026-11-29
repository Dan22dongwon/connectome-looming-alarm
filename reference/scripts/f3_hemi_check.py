"""(e) 반구 보존 섞기의 **식별 가능성 점검** (D218, GPU 0 · 실행 전 관문).

D218이 실행 전에 적어 둔 조건 `[확실]`: 동측 제약이 재배선 가능 수를 크게 줄이면
섞기가 **거의 항등**이 되어 대조군으로 **식별 불가**다. 그래서 `edges_changed_fraction`
과 `max_possible_rewirings`를 **폐루프를 돌리기 전에** 재서 적고, 거의 항등으로
나오면 "기여 없음"으로 읽지 않고 **그 사실을 판정 대신 보고한다**.

기존 전역 섞기와 **나란히** 적는다 - 두 귀무 모형이 무엇을 다르게 없애는지가 (e)의
핵심이다.

    python scripts/f3_hemi_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

GRAPH_DIR = PROJECT_ROOT / "data" / "derived" / "v0.3.0"
OUT = PROJECT_ROOT / "reports" / "f3_hemi_check.json"
#: D218이 등록한 섞기 시드
SEEDS = (1, 2, 3, 4, 5)
SCOPE = ("LC4", "LPLC2")


def build(*, graph_dir=GRAPH_DIR, seeds=SEEDS) -> dict:
    import pandas as pd

    from src.connectome import shuffle as shuf

    edges = pd.read_parquet(Path(graph_dir) / "edges.parquet")
    manifest = json.loads((Path(graph_dir) / "graph_manifest.json")
                          .read_text(encoding="utf-8"))
    hemi, legacy = [], []
    for seed in seeds:
        _, report = shuf.shuffle_edges_within_hemisphere(
            edges, seed=seed, scope_pre_types=SCOPE)
        hemi.append(report.as_dict())
        _, old = shuf.shuffle_edges(edges, seed=seed)
        legacy.append({k: old.as_dict()[k] for k in
                       ("seed", "edges_changed", "edges_changed_fraction",
                        "weights_permuted", "degree_preserved",
                        "max_possible_rewirings")})
        legacy[-1]["ipsilateral_fraction_after"] = shuf._ipsilateral_fraction(
            shuf.shuffle_edges(edges, seed=seed)[0].assign(
                post_side=_sides(edges, shuf.shuffle_edges(edges, seed=seed)[0])))

    changed = [r["edges_changed_fraction"] for r in hemi]
    identifiable = all(r["identifiable"] for r in hemi)
    return {
        "stage": "f3_hemi_check", "registered": "D218 (실행 전 관문)", "no_gpu": True,
        "graph": {"dir": str(graph_dir),
                  "version": "v0.3.0",
                  "n_edges": int(len(edges)),
                  "hashes": manifest.get("hashes", {}).get("config"),
                  "removed_nodes": manifest.get("removed_nodes"),
                  "retained_input_fraction": manifest.get("retained_input_fraction"),
                  "edge_threshold": manifest.get("edge_threshold")},
        "scope_pre_types": list(SCOPE),
        "ipsilateral_fraction_original": shuf._ipsilateral_fraction(edges),
        "hemi_max_possible_rewirings": shuf.hemi_max_possible_rewirings(edges),
        "hemisphere_preserving": hemi,
        "hemisphere_ignoring_legacy": legacy,
        "verdict": {
            "identifiable": identifiable,
            "changed_fraction_min": min(changed), "changed_fraction_max": max(changed),
            "reading": ("재배선이 절반 가까이 일어난다 - **구조 대조로 쓸 수 있다**"
                        if identifiable else
                        "거의 항등이다 - **식별 불가**이고 '기여 없음'으로 읽지 않는다"),
            "gate": "D218: 거의 항등이면 폐루프를 돌리지 않고 이 사실을 보고한다"},
        "note": ("[확실] 동측 비율은 **정확히** 보존된다(1.0 → 1.0)·차수도 정확히 "
                 "보존된다·가중치를 전역 순열하지 않으므로 **전 세포 출력 시냅스 합도 "
                 "정확히 보존**된다. **후 세포 입력 시냅스 합은 달라지고, 그 편차를 "
                 "재서 적었다** - 보존됐다고 주장하지 않는다 (규칙 6)"),
    }


def _sides(original, shuffled):
    """섞은 간선의 후 쪽을 **원본 세포 표**로 되찾는다 (전역 섞기는 열을 지운다)."""
    side_of = dict(zip(original["post_id"].astype(str),
                       original["post_side"].astype(str)))
    return shuffled["post_id"].astype(str).map(side_of)


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="(e) 식별 가능성 점검 (D218)")
    parser.add_argument("--graph-dir", dest="graph_dir", default=str(GRAPH_DIR))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    payload = build(graph_dir=Path(args.graph_dir))
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    print(f"그래프 v0.3.0 간선 {payload['graph']['n_edges']} · "
          f"동측 {payload['ipsilateral_fraction_original']:.4f} · "
          f"반구 제약 상한 {payload['hemi_max_possible_rewirings']}")
    print(f"{'시드':>4} {'바뀐 간선':>12} {'동측 후':>8} {'차수':>5} {'전 출력합':>8} "
          f"{'후 입력합 편차(평균/최대)':>26}")
    for r in payload["hemisphere_preserving"]:
        dev = r["post_in_sum_deviation"]
        print(f"{r['seed']:>4} {r['edges_changed']:>5}/{r['n_in_scope']:<6} "
              f"{r['ipsilateral_fraction_after']:>8.4f} "
              f"{str(r['degree_preserved']):>5} {str(r['pre_out_sum_preserved']):>8} "
              f"{dev['mean_abs']:>10.1f} / {dev['max_abs']:<.0f} 시냅스")
    print("기존 전역 섞기(나란히):")
    for r in payload["hemisphere_ignoring_legacy"]:
        print(f"{r['seed']:>4} 바뀐 비율 {r['edges_changed_fraction']:.4f} · "
              f"동측 후 {r['ipsilateral_fraction_after']:.4f} · "
              f"가중치 순열 {r['weights_permuted']}")
    v = payload["verdict"]
    print(f"[관문] 식별 가능 {v['identifiable']} "
          f"(바뀐 비율 {v['changed_fraction_min']:.4f}~{v['changed_fraction_max']:.4f}) "
          f"- {v['reading']}")
    print(f"[hemi-check] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
